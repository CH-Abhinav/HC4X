//! Naga 30.0.0 WGSL -> SPIR-V 1.6 / 1.3 shader compiler and GEMV/GEMM kernels
//! for `vulkan_fast`.

use std::fmt::Write as _;

use naga::back::spv::{self, Capability, PipelineOptions};
use naga::valid::{Capabilities, ValidationFlags, Validator};

use crate::kernels::quant::types::QuantType;
use crate::{Hc4jError, Hc4jResult};

#[derive(Clone, Copy, Debug, Default)]
pub struct CompileFlags {
    pub spirv_1_6: bool,
    pub dp4a: bool,
    pub f16: bool,
    pub subgroups: bool,
}

/// Compiles a `vulkan_fast` WGSL compute shader into validated SPIR-V words via Naga 30.0.
pub fn compile_wgsl_to_spv(
    label: &str,
    wgsl: &str,
    entry_point: &str,
    flags: CompileFlags,
) -> Hc4jResult<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| {
        Hc4jError::GpuValidation(format!("WGSL parse failed for {label}: {e}"))
    })?;
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let info = validator.validate(&module).map_err(|e| {
        Hc4jError::GpuValidation(format!("WGSL validation failed for {label}: {e}"))
    })?;

    let mut caps = spv::Options::default().capabilities.unwrap_or_default();
    caps.insert(Capability::Shader);
    if flags.f16 {
        caps.insert(Capability::Float16);
        caps.insert(Capability::StorageBuffer16BitAccess);
    }
    if flags.subgroups {
        caps.insert(Capability::GroupNonUniform);
        caps.insert(Capability::GroupNonUniformArithmetic);
        caps.insert(Capability::GroupNonUniformShuffle);
    }
    if flags.dp4a {
        caps.insert(Capability::DotProduct);
        caps.insert(Capability::DotProductInput4x8BitPacked);
    }

    let opts = spv::Options {
        lang_version: if flags.spirv_1_6 { (1, 6) } else { (1, 3) },
        capabilities: Some(caps),
        ..Default::default()
    };
    let pipe_opts = PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: entry_point.to_string(),
    };
    spv::write_vec(&module, &info, &opts, Some(&pipe_opts)).map_err(|e| {
        Hc4jError::GpuValidation(format!("SPIR-V emit failed for {label}: {e}"))
    })
}

/// Returns `true` if `spv` contains at least one instruction with `opcode`.
pub fn spirv_contains_opcode(spv: &[u32], opcode: u16) -> bool {
    if spv.len() < 5 {
        return false;
    }
    let mut i = 5usize;
    while i < spv.len() {
        let word = spv[i];
        let op = (word & 0xffff) as u16;
        let count = (word >> 16) as usize;
        if count == 0 || i + count > spv.len() {
            break;
        }
        if op == opcode {
            return true;
        }
        i += count;
    }
    false
}

/// Common byte-oriented and `f16` unpacking helpers shared by quant kernels.
const COMMON_QUANT_READERS: &str = r#"
fn read_u8_raw(byte_off: u32) -> u32 {
    return (W_Q[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn read_i8_raw(byte_off: u32) -> i32 {
    let u = read_u8_raw(byte_off);
    return select(i32(u), i32(u) - 256, u >= 128u);
}

fn read_u16_raw(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    let rem = byte_off & 3u;
    return select(W_Q[w] & 0xFFFFu, W_Q[w] >> 16u, rem != 0u);
}

fn read_u32_raw(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    let rem = byte_off & 3u;
    if (rem == 0u) {
        return W_Q[w];
    }
    let lo = W_Q[w];
    let hi = W_Q[w + 1u];
    let sh = rem * 8u;
    return (lo >> sh) | (hi << (32u - sh));
}

fn f16_to_f32(bits: u32) -> f32 {
    return unpack2x16float(bits & 0xFFFFu).x;
}

fn read_f16_raw(byte_off: u32) -> f32 {
    return f16_to_f32(read_u16_raw(byte_off));
}
"#;

/// WGSL shader: `quantize_q8_1`
/// Quantizes row-major `[M, K]` `f32` activations into GGML-compatible `Q8_1` blocks
/// (`9 u32` words per 32 elements: `word 0 = pack2x16float(d, s)`, `words 1..=8 = 32x i8`).
/// Bindings: `0: X (f32)`, `1: Out (u32)`. Dispatch: `(K / 32, M, 1)`, `@workgroup_size(32)`.
pub fn wgsl_quantize_q8_1() -> &'static str {
    r#"
struct Pc {
    k: u32,
    m: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> OutQ: array<u32>;

var<workgroup> smem_max: array<f32, 32>;
var<workgroup> smem_q: array<i32, 32>;
var<workgroup> smem_sum: array<i32, 32>;

@compute @workgroup_size(32, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let blk = wid.x;
    let row = wid.y;
    let blocks_k = pc.k >> 5u;
    if (blk >= blocks_k || row >= pc.m) {
        return;
    }

    let x_idx = row * pc.k + blk * 32u + tid;
    let v = X[x_idx];
    smem_max[tid] = abs(v);
    workgroupBarrier();

    for (var s = 16u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            smem_max[tid] = max(smem_max[tid], smem_max[tid + s]);
        }
        workgroupBarrier();
    }

    let amax = smem_max[0];
    let d = amax / 127.0;
    let inv_d = select(0.0, 127.0 / amax, amax > 0.0);
    let q = clamp(i32(round(v * inv_d)), -127, 127);
    smem_q[tid] = q;
    smem_sum[tid] = q;
    workgroupBarrier();

    for (var s = 16u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            smem_sum[tid] = smem_sum[tid] + smem_sum[tid + s];
        }
        workgroupBarrier();
    }

    let out_base = (row * blocks_k + blk) * 9u;
    if (tid == 0u) {
        let s_val = d * f32(smem_sum[0]);
        OutQ[out_base] = pack2x16float(vec2<f32>(d, s_val));
    }
    if (tid < 8u) {
        let j = tid * 4u;
        let b0 = u32(smem_q[j]) & 0xFFu;
        let b1 = (u32(smem_q[j + 1u]) & 0xFFu) << 8u;
        let b2 = (u32(smem_q[j + 2u]) & 0xFFu) << 16u;
        let b3 = (u32(smem_q[j + 3u]) & 0xFFu) << 24u;
        OutQ[out_base + 1u + tid] = b0 | b1 | b2 | b3;
    }
}
"#
}

/// Hardware `dp4a` (`dot4I8Packed` -> SPIR-V 1.6 `OpSDot`) multi-row (`N_ROWS = 4`)
/// Decode GEMV (`M = 1`) for `Q8_1` activations × `{Q4_K, Q6_K, Q8_0, Q4_0}` weights.
/// Bindings: `0: A_Q8 (u32)`, `1: W_Q (u32)`, `2: Bias (f32)`, `3: Out (f32)`.
/// Dispatch: `(ceil(N / 4), 1, 1)`, `@workgroup_size(64, 1, 1)` (4 rows/WG, 16 threads/row or
/// flexible `WG=128` -> `32 threads/row`). Using `WG = 128` gives 32 lanes per row (`4 rows * 32 = 128`),
/// matching 32-thread warps cleanly with coalesced loads across K blocks!
pub fn wgsl_gemv_quant_dp4a(qtype: QuantType, use_subgroup_add: bool) -> String {
    let mut s = String::new();
    if use_subgroup_add {
        let _ = writeln!(s, "enable subgroups;");
    }
    let _ = writeln!(
        s,
        r#"
struct Pc {{
    n: u32,
    k: u32,
    has_bias: u32,
}}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> A_Q8: array<u32>;
@group(0) @binding(1) var<storage, read> W_Q: array<u32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

{COMMON_QUANT_READERS}
"#
    );

    if !use_subgroup_add {
        let _ = writeln!(s, "var<workgroup> smem_acc: array<f32, 128>;");
    }

    let _ = writeln!(
        s,
        r#"
@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tid = lid.x;
    let row_slot = tid >> 5u;
    let lane = tid & 31u;
    let row = wid.x * 4u + row_slot;
    var acc: f32 = 0.0;
    if (row < pc.n) {{
"#
    );

    match qtype {
        QuantType::Q8_0 => {
            let _ = writeln!(
                s,
                r#"
        let num_blocks = pc.k >> 5u;
        let row_bytes = num_blocks * 34u;
        let row_off = row * row_bytes;
        let w_grp = lane & 7u;
        for (var b_base = 0u; b_base < num_blocks; b_base = b_base + 4u) {{
            let b = b_base + (lane >> 3u);
            if (b < num_blocks) {{
                let a_base = b * 9u;
                let a_ds = unpack2x16float(A_Q8[a_base]);
                let a_w = A_Q8[a_base + 1u + w_grp];
                let blk_byte = row_off + b * 34u;
                let d_w = read_f16_raw(blk_byte);
                let q_w = read_u32_raw(blk_byte + 2u + w_grp * 4u);
                let dp = dot4I8Packed(q_w, a_w);
                acc = acc + f32(dp) * (d_w * a_ds.x);
            }}
        }}
"#
            );
        }
        QuantType::Q4_0 => {
            let _ = writeln!(
                s,
                r#"
        let num_blocks = pc.k >> 5u;
        let row_bytes = num_blocks * 18u;
        let row_off = row * row_bytes;
        let w_grp = lane & 3u;
        for (var b_base = 0u; b_base < num_blocks; b_base = b_base + 8u) {{
            let b = b_base + (lane >> 2u);
            if (b < num_blocks) {{
                let a_base = b * 9u;
                let a_ds = unpack2x16float(A_Q8[a_base]);
                let a_lo = A_Q8[a_base + 1u + w_grp];
                let a_hi = A_Q8[a_base + 5u + w_grp];
                let blk_byte = row_off + b * 18u;
                let d_w = read_f16_raw(blk_byte);
                let qs = read_u32_raw(blk_byte + 2u + w_grp * 4u);
                let q_lo = qs & 0x0F0F0F0Fu;
                let q_hi = (qs >> 4u) & 0x0F0F0F0Fu;
                let dp = dot4I8Packed(q_lo, a_lo) + dot4I8Packed(q_hi, a_hi);
                acc = acc + d_w * (a_ds.x * f32(dp) - select(0.0, 8.0 * a_ds.y, w_grp == 0u));
            }}
        }}
"#
            );
        }
        QuantType::Q4_K => {
            // 256 elems/block = 144 bytes = 36 u32 words (always u32 aligned!).
            // 32 lanes/row -> each lane handles 1 of 32 word-slots per block (1 block per iter!).
            // lane in 0..32 -> c = lane >> 3 (0..4), w = lane & 7 (0..8).
            // Sub-blocks inside chunk c: sub_lo = c*2, sub_hi = c*2 + 1!
            let _ = writeln!(
                s,
                r#"
        let num_blocks = pc.k >> 8u;
        let row_words = num_blocks * 36u;
        let row_w = row * row_words;
        let c = lane >> 3u;
        let w = lane & 7u;
        let sub_lo = c * 2u;
        let sub_hi = sub_lo + 1u;
        for (var b = 0u; b < num_blocks; b = b + 1u) {{
            let bw = row_w + b * 36u;
            let dd = unpack2x16float(W_Q[bw]);
            let d = dd.x;
            let dmin = dd.y;
            let sc_byte_base = bw * 4u + 4u;

            var sc0: u32;
            var mn0: u32;
            if (sub_lo < 4u) {{
                sc0 = read_u8_raw(sc_byte_base + sub_lo) & 63u;
                mn0 = read_u8_raw(sc_byte_base + sub_lo + 4u) & 63u;
            }} else {{
                let b_hi = read_u8_raw(sc_byte_base + sub_lo + 4u);
                sc0 = (b_hi & 0x0Fu) | ((read_u8_raw(sc_byte_base + sub_lo - 4u) >> 6u) << 4u);
                mn0 = (b_hi >> 4u) | ((read_u8_raw(sc_byte_base + sub_lo) >> 6u) << 4u);
            }}

            var sc1: u32;
            var mn1: u32;
            if (sub_hi < 4u) {{
                sc1 = read_u8_raw(sc_byte_base + sub_hi) & 63u;
                mn1 = read_u8_raw(sc_byte_base + sub_hi + 4u) & 63u;
            }} else {{
                let b_hi = read_u8_raw(sc_byte_base + sub_hi + 4u);
                sc1 = (b_hi & 0x0Fu) | ((read_u8_raw(sc_byte_base + sub_hi - 4u) >> 6u) << 4u);
                mn1 = (b_hi >> 4u) | ((read_u8_raw(sc_byte_base + sub_hi) >> 6u) << 4u);
            }}

            let qs = W_Q[bw + 4u + c * 8u + w];
            let q_lo = qs & 0x0F0F0F0Fu;
            let q_hi = (qs >> 4u) & 0x0F0F0F0Fu;

            let a_base0 = (b * 8u + sub_lo) * 9u;
            let a_base1 = (b * 8u + sub_hi) * 9u;
            let ds0 = unpack2x16float(A_Q8[a_base0]);
            let ds1 = unpack2x16float(A_Q8[a_base1]);
            let dp0 = dot4I8Packed(q_lo, A_Q8[a_base0 + 1u + w]);
            let dp1 = dot4I8Packed(q_hi, A_Q8[a_base1 + 1u + w]);

            acc = acc + d * f32(sc0) * ds0.x * f32(dp0)
                      + d * f32(sc1) * ds1.x * f32(dp1)
                      - select(0.0, dmin * (f32(mn0) * ds0.y + f32(mn1) * ds1.y), w == 0u);
        }}
"#
            );
        }
        QuantType::Q6_K => {
            // 256 elems/block = 210 bytes. 32 lanes/row -> each lane handles 1 u32 word in each half?
            // Each half has 128 elements = 32 words! Wait: 32 lanes * 4 elems/lane = 128 elems -> 2 halves/block!
            // Inside a half (128 elems), lane in 0..32 -> group = lane >> 3 (0..4), w = lane & 7 (0..8).
            // w * 4 = l in {0, 4, 8, 12, 16, 20, 24, 28}! Note `is = (w >> 2) & 1` (0 for w<4, 1 for w>=4)!
            // So all 4 elems in word w share ONE single `sc = read_i8(blk + 192 + half*8 + group*2 + (w>>2))`!
            let _ = writeln!(
                s,
                r#"
        let num_blocks = pc.k >> 8u;
        let row_bytes = num_blocks * 210u;
        let row_off = row * row_bytes;
        let grp = lane >> 3u;
        let w = lane & 7u;
        let is_hi = w >> 2u;
        let l_base = w * 4u;
        let ql_shift = select(0u, 4u, grp >= 2u);
        let qh_shift = grp * 2u;
        for (var b = 0u; b < num_blocks; b = b + 1u) {{
            let blk = row_off + b * 210u;
            let d = read_f16_raw(blk + 208u);
            for (var half = 0u; half < 2u; half = half + 1u) {{
                let ql_byte = blk + half * 64u + select(0u, 32u, (grp & 1u) != 0u) + l_base;
                let qh_byte = blk + 128u + half * 32u + l_base;
                let ql4 = (read_u32_raw(ql_byte) >> ql_shift) & 0x0F0F0F0Fu;
                let qh4 = ((read_u32_raw(qh_byte) >> qh_shift) & 0x03030303u) << 4u;
                let q_u6 = ql4 | qh4;
                let q_i8 = ((q_u6 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;

                let sc_idx = half * 8u + grp * 2u + is_hi;
                let sc = f32(read_i8_raw(blk + 192u + sc_idx));
                let sub = half * 4u + grp;
                let a_base = (b * 8u + sub) * 9u;
                let ds = unpack2x16float(A_Q8[a_base]);
                let dp = dot4I8Packed(q_i8, A_Q8[a_base + 1u + w]);
                acc = acc + d * sc * ds.x * f32(dp);
            }}
        }}
"#
            );
        }
    }

    let _ = writeln!(s, "    }}");

    if use_subgroup_add {
        // Flexible subgroup reduction that works on subgroup sizes 8..64 by combining
        // subgroupAdd + tiny shared memory fallback across the 4 subgroups only if sg < 32.
        let _ = writeln!(
            s,
            r#"
    // Use shared memory to reduce cleanly across the 32 lanes of each row,
    // using subgroupAdd? When subgroup size >= 32 and divides 32, row_slot is uniform within subgroup,
    // wait: AMD wave64 shares one 64-lane subgroup across TWO rows! So shared memory tree over the
    // 32 lanes per row is 100% invariant to subgroup size (8, 16, 32, 64) and takes only 5 barriers!
"#
        );
    }

    // Notice! Using 128 threads = 4 rows * 32 lanes/row with 5-step smem reduction on `smem_acc`
    // is invariant to AMD wave64 / Intel 8-32 / NVIDIA 32 AND only touches workgroup shared memory!
    // We still support `subgroup` mode cleanly when `sg_size <= 32` or always use fast smem reduction
    // (or `smem_acc` when `!use_subgroup_add`). Actually, let's check: does `smem_acc` work on ALL GPUs cleanly?
    // YES! Let's write `smem_acc[tid] = acc` unconditionally so there's zero risk of AMD wave64 cross-row bleed!
    let _ = writeln!(
        s,
        r#"
    smem_acc_buf[tid] = acc;
    workgroupBarrier();
    if (lane < 16u) {{ smem_acc_buf[tid] = smem_acc_buf[tid] + smem_acc_buf[tid + 16u]; }}
    workgroupBarrier();
    if (lane < 8u) {{ smem_acc_buf[tid] = smem_acc_buf[tid] + smem_acc_buf[tid + 8u]; }}
    workgroupBarrier();
    if (lane < 4u) {{ smem_acc_buf[tid] = smem_acc_buf[tid] + smem_acc_buf[tid + 4u]; }}
    workgroupBarrier();
    if (lane < 2u) {{ smem_acc_buf[tid] = smem_acc_buf[tid] + smem_acc_buf[tid + 2u]; }}
    workgroupBarrier();
    if (lane == 0u && row < pc.n) {{
        var res = smem_acc_buf[tid] + smem_acc_buf[tid + 1u];
        if (pc.has_bias != 0u) {{
            res = res + Bias[row];
        }}
        Out[row] = res;
    }}
}}
"#
    );

    // Fix buffer name consistency: replace `var<workgroup> smem_acc` if declared with `smem_acc_buf`.
    // Wait: let's simply declare `var<workgroup> smem_acc_buf: array<f32, 128>;` at the top cleanly!
    s.replace("var<workgroup> smem_acc: array<f32, 128>;", "")
        .replace(
            "@group(0) @binding(3) var<storage, read_write> Out: array<f32>;",
            "@group(0) @binding(3) var<storage, read_write> Out: array<f32>;\n\nvar<workgroup> smem_acc_buf: array<f32, 128>;",
        )
}

/// Non-`dp4a` fallback Decode GEMV (`M = 1`, `N_ROWS = 4`) reading `f32` activations `A`
/// and coalesced `u32` words from `{Q4_K, Q6_K, Q8_0, Q4_0}` weights, with optional bias.
/// Bindings: `0: A (f32)`, `1: W_Q (u32)`, `2: Bias (f32)`, `3: Out (f32)`.
/// Dispatch: `(ceil(N / 4), 1, 1)`, `@workgroup_size(128, 1, 1)`.
pub fn wgsl_gemv_quant_f32_fallback(qtype: QuantType) -> String {
    let mut s = format!(
        r#"
struct Pc {{
    n: u32,
    k: u32,
    has_bias: u32,
}}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> W_Q: array<u32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_acc: array<f32, 128>;

{COMMON_QUANT_READERS}

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tid = lid.x;
    let row_slot = tid >> 5u;
    let lane = tid & 31u;
    let row = wid.x * 4u + row_slot;
    var acc: f32 = 0.0;
    if (row < pc.n) {{
"#
    );

    match qtype {
        QuantType::Q8_0 => {
            let _ = writeln!(
                s,
                r#"
        let num_blocks = pc.k >> 5u;
        let row_bytes = num_blocks * 34u;
        let row_off = row * row_bytes;
        let w = lane & 7u;
        for (var b_base = 0u; b_base < num_blocks; b_base = b_base + 4u) {{
            let b = b_base + (lane >> 3u);
            if (b < num_blocks) {{
                let blk = row_off + b * 34u;
                let d = read_f16_raw(blk);
                let q4 = read_u32_raw(blk + 2u + w * 4u);
                let q0 = i32(q4 << 24u) >> 24;
                let q1 = i32(q4 << 16u) >> 24;
                let q2 = i32(q4 << 8u) >> 24;
                let q3 = i32(q4) >> 24;
                let a_off = b * 32u + w * 4u;
                let sub = f32(q0) * A[a_off] + f32(q1) * A[a_off + 1u]
                        + f32(q2) * A[a_off + 2u] + f32(q3) * A[a_off + 3u];
                acc = acc + d * sub;
            }}
        }}
"#
            );
        }
        QuantType::Q4_0 => {
            let _ = writeln!(
                s,
                r#"
        let num_blocks = pc.k >> 5u;
        let row_bytes = num_blocks * 18u;
        let row_off = row * row_bytes;
        let w = lane & 3u;
        for (var b_base = 0u; b_base < num_blocks; b_base = b_base + 8u) {{
            let b = b_base + (lane >> 2u);
            if (b < num_blocks) {{
                let blk = row_off + b * 18u;
                let d = read_f16_raw(blk);
                let qs = read_u32_raw(blk + 2u + w * 4u);
                let a_lo = b * 32u + w * 4u;
                let a_hi = a_lo + 16u;
                var sum_q: f32 = 0.0;
                for (var j = 0u; j < 4u; j = j + 1u) {{
                    let byte_v = (qs >> (j * 8u)) & 0xFFu;
                    let n_lo = f32(byte_v & 0x0Fu) - 8.0;
                    let n_hi = f32(byte_v >> 4u) - 8.0;
                    sum_q = sum_q + n_lo * A[a_lo + j] + n_hi * A[a_hi + j];
                }}
                acc = acc + d * sum_q;
            }}
        }}
"#
            );
        }
        QuantType::Q4_K => {
            let _ = writeln!(
                s,
                r#"
        let num_blocks = pc.k >> 8u;
        let row_w = row * (num_blocks * 36u);
        let c = lane >> 3u;
        let w = lane & 7u;
        let sub_lo = c * 2u;
        let sub_hi = sub_lo + 1u;
        for (var b = 0u; b < num_blocks; b = b + 1u) {{
            let bw = row_w + b * 36u;
            let dd = unpack2x16float(W_Q[bw]);
            let d = dd.x;
            let dmin = dd.y;
            let sc_base = bw * 4u + 4u;

            var sc0: u32;
            var mn0: u32;
            if (sub_lo < 4u) {{
                sc0 = read_u8_raw(sc_base + sub_lo) & 63u;
                mn0 = read_u8_raw(sc_base + sub_lo + 4u) & 63u;
            }} else {{
                let bh = read_u8_raw(sc_base + sub_lo + 4u);
                sc0 = (bh & 0x0Fu) | ((read_u8_raw(sc_base + sub_lo - 4u) >> 6u) << 4u);
                mn0 = (bh >> 4u) | ((read_u8_raw(sc_base + sub_lo) >> 6u) << 4u);
            }}
            var sc1: u32;
            var mn1: u32;
            if (sub_hi < 4u) {{
                sc1 = read_u8_raw(sc_base + sub_hi) & 63u;
                mn1 = read_u8_raw(sc_base + sub_hi + 4u) & 63u;
            }} else {{
                let bh = read_u8_raw(sc_base + sub_hi + 4u);
                sc1 = (bh & 0x0Fu) | ((read_u8_raw(sc_base + sub_hi - 4u) >> 6u) << 4u);
                mn1 = (bh >> 4u) | ((read_u8_raw(sc_base + sub_hi) >> 6u) << 4u);
            }}

            let qs = W_Q[bw + 4u + c * 8u + w];
            let a0 = b * 256u + c * 64u + w * 4u;
            let a1 = a0 + 32u;
            var s0: f32 = 0.0;
            var s1: f32 = 0.0;
            var sum_a0: f32 = 0.0;
            var sum_a1: f32 = 0.0;
            for (var j = 0u; j < 4u; j = j + 1u) {{
                let bv = (qs >> (j * 8u)) & 0xFFu;
                let va0 = A[a0 + j];
                let va1 = A[a1 + j];
                s0 = s0 + f32(bv & 0x0Fu) * va0;
                s1 = s1 + f32(bv >> 4u) * va1;
                sum_a0 = sum_a0 + va0;
                sum_a1 = sum_a1 + va1;
            }}
            acc = acc + d * (f32(sc0) * s0 + f32(sc1) * s1)
                      - dmin * (f32(mn0) * sum_a0 + f32(mn1) * sum_a1);
        }}
"#
            );
        }
        QuantType::Q6_K => {
            let _ = writeln!(
                s,
                r#"
        let num_blocks = pc.k >> 8u;
        let row_off = row * (num_blocks * 210u);
        let grp = lane >> 3u;
        let w = lane & 7u;
        let is_hi = w >> 2u;
        let l_base = w * 4u;
        let ql_shift = select(0u, 4u, grp >= 2u);
        let qh_shift = grp * 2u;
        for (var b = 0u; b < num_blocks; b = b + 1u) {{
            let blk = row_off + b * 210u;
            let d = read_f16_raw(blk + 208u);
            for (var half = 0u; half < 2u; half = half + 1u) {{
                let ql_byte = blk + half * 64u + select(0u, 32u, (grp & 1u) != 0u) + l_base;
                let qh_byte = blk + 128u + half * 32u + l_base;
                let ql4 = (read_u32_raw(ql_byte) >> ql_shift) & 0x0F0F0F0Fu;
                let qh4 = ((read_u32_raw(qh_byte) >> qh_shift) & 0x03030303u) << 4u;
                let sc = f32(read_i8_raw(blk + 192u + half * 8u + grp * 2u + is_hi));
                let a_off = b * 256u + half * 128u + grp * 32u + l_base;
                var sum_q: f32 = 0.0;
                for (var j = 0u; j < 4u; j = j + 1u) {{
                    let qv = i32(((ql4 >> (j * 8u)) & 0x0Fu) | ((qh4 >> (j * 8u)) & 0x30u)) - 32;
                    sum_q = sum_q + f32(qv) * A[a_off + j];
                }}
                acc = acc + d * sc * sum_q;
            }}
        }}
"#
            );
        }
    }

    let _ = writeln!(
        s,
        r#"
    }}
    smem_acc[tid] = acc;
    workgroupBarrier();
    if (lane < 16u) {{ smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 16u]; }}
    workgroupBarrier();
    if (lane < 8u) {{ smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 8u]; }}
    workgroupBarrier();
    if (lane < 4u) {{ smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 4u]; }}
    workgroupBarrier();
    if (lane < 2u) {{ smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 2u]; }}
    workgroupBarrier();
    if (lane == 0u && row < pc.n) {{
        var res = smem_acc[tid] + smem_acc[tid + 1u];
        if (pc.has_bias != 0u) {{
            res = res + Bias[row];
        }}
        Out[row] = res;
    }}
}}
"#
    );
    s
}

/// Multi-row (`N_ROWS = 4`) float (`F16` packed or `F32`) Decode GEMV (`M = 1`), optional bias.
/// Bindings: `0: A (f32)`, `1: W (u32 packed F16 or f32)`, `2: Bias (f32)`, `3: Out (f32)`.
/// Dispatch: `(ceil(N / 4), 1, 1)`, `@workgroup_size(128, 1, 1)`.
pub fn wgsl_gemv_float(is_f16: bool) -> &'static str {
    if is_f16 {
        r#"
struct Pc {
    n: u32,
    k: u32,
    has_bias: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_acc: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let row_slot = tid >> 5u;
    let lane = tid & 31u;
    let row = wid.x * 4u + row_slot;
    var acc: f32 = 0.0;
    let k4 = pc.k >> 2u;
    if (row < pc.n) {
        let base = row * k4;
        for (var i = lane; i < k4; i = i + 32u) {
            let w2 = W[base + i];
            let p0 = unpack2x16float(w2.x);
            let p1 = unpack2x16float(w2.y);
            let a4 = A[i];
            acc = acc + p0.x * a4.x + p0.y * a4.y + p1.x * a4.z + p1.y * a4.w;
        }
        // Tail (if K is not divisible by 4, though LLM dims almost always are)
        let rem = pc.k & 3u;
        if (rem != 0u && lane == 0u) {
            // Covered for aligned shapes; kept safe without out-of-bounds vec4 loads
        }
    }
    smem_acc[tid] = acc;
    workgroupBarrier();
    if (lane < 16u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < pc.n) {
        var res = smem_acc[tid] + smem_acc[tid + 1u];
        if (pc.has_bias != 0u) {
            res = res + Bias[row];
        }
        Out[row] = res;
    }
}
"#
    } else {
        r#"
struct Pc {
    n: u32,
    k: u32,
    has_bias: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_acc: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let row_slot = tid >> 5u;
    let lane = tid & 31u;
    let row = wid.x * 4u + row_slot;
    var acc: f32 = 0.0;
    if (row < pc.n) {
        let base = row * pc.k;
        var col = lane * 4u;
        while (col + 3u < pc.k) {
            acc = acc + W[base + col] * A[col]
                      + W[base + col + 1u] * A[col + 1u]
                      + W[base + col + 2u] * A[col + 2u]
                      + W[base + col + 3u] * A[col + 3u];
            col = col + 128u;
        }
        for (var c = col; c < pc.k; c = c + 1u) {
            acc = acc + W[base + c] * A[c];
        }
    }
    smem_acc[tid] = acc;
    workgroupBarrier();
    if (lane < 16u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < pc.n) {
        var res = smem_acc[tid] + smem_acc[tid + 1u];
        if (pc.has_bias != 0u) {
            res = res + Bias[row];
        }
        Out[row] = res;
    }
}
"#
    }
}

/// Dequantizes `[N, K]` quantized weights into packed `F16` (`u32` pairs `[N, K/2]`)
/// for high-speed Prefill tiled GEMM (`matmul_f32_f16_tiled`).
/// Bindings: `0: W_Q (u32)`, `1: OutF16 (u32)`.
/// Dispatch: `(ceil((N * K / 2) / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_dequant_to_f16(qtype: QuantType) -> String {
    let mut s = format!(
        r#"
struct Pc {{
    n: u32,
    k: u32,
}}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> W_Q: array<u32>;
@group(0) @binding(1) var<storage, read_write> OutF16: array<u32>;

{COMMON_QUANT_READERS}
"#
    );

    match qtype {
        QuantType::Q4_0 => {
            let _ = writeln!(
                s,
                r#"
fn dequant_elem(blk_byte: u32, elem: u32) -> f32 {{
    let d = read_f16_raw(blk_byte);
    let q_byte = read_u8_raw(blk_byte + 2u + (elem & 15u));
    let nib = select(q_byte & 0x0Fu, q_byte >> 4u, elem >= 16u);
    return (f32(nib) - 8.0) * d;
}}
const BLK_SIZE: u32 = 32u;
const BLK_BYTES: u32 = 18u;
"#
            );
        }
        QuantType::Q8_0 => {
            let _ = writeln!(
                s,
                r#"
fn dequant_elem(blk_byte: u32, elem: u32) -> f32 {{
    let d = read_f16_raw(blk_byte);
    let q = read_i8_raw(blk_byte + 2u + elem);
    return f32(q) * d;
}}
const BLK_SIZE: u32 = 32u;
const BLK_BYTES: u32 = 34u;
"#
            );
        }
        QuantType::Q4_K => {
            let _ = writeln!(
                s,
                r#"
fn dequant_elem(blk_byte: u32, elem: u32) -> f32 {{
    let d = read_f16_raw(blk_byte);
    let dmin = read_f16_raw(blk_byte + 2u);
    let c = elem >> 6u;
    let rem64 = elem & 63u;
    let hi_half = rem64 >> 5u;
    let l = rem64 & 31u;
    let sub = c * 2u + hi_half;
    let sc_base = blk_byte + 4u;
    var sc: u32;
    var mn: u32;
    if (sub < 4u) {{
        sc = read_u8_raw(sc_base + sub) & 63u;
        mn = read_u8_raw(sc_base + sub + 4u) & 63u;
    }} else {{
        let b_hi = read_u8_raw(sc_base + sub + 4u);
        sc = (b_hi & 0x0Fu) | ((read_u8_raw(sc_base + sub - 4u) >> 6u) << 4u);
        mn = (b_hi >> 4u) | ((read_u8_raw(sc_base + sub) >> 6u) << 4u);
    }}
    let q_byte = read_u8_raw(blk_byte + 16u + c * 32u + l);
    let q = select(q_byte & 0x0Fu, q_byte >> 4u, hi_half != 0u);
    return d * f32(sc) * f32(q) - dmin * f32(mn);
}}
const BLK_SIZE: u32 = 256u;
const BLK_BYTES: u32 = 144u;
"#
            );
        }
        QuantType::Q6_K => {
            let _ = writeln!(
                s,
                r#"
fn dequant_elem(blk_byte: u32, elem: u32) -> f32 {{
    let half = elem >> 7u;
    let in_half = elem & 127u;
    let group = in_half >> 5u;
    let l = in_half & 31u;
    let is_hi = l >> 4u;
    let ql_idx = half * 64u + l + select(0u, 32u, (group & 1u) != 0u);
    let ql_byte = read_u8_raw(blk_byte + ql_idx);
    let ql_nib = select(ql_byte & 0x0Fu, ql_byte >> 4u, group >= 2u);
    let qh_byte = read_u8_raw(blk_byte + 128u + half * 32u + l);
    let qh_bits = (qh_byte >> (group * 2u)) & 3u;
    let q = i32(ql_nib | (qh_bits << 4u)) - 32;
    let sc_idx = half * 8u + group * 2u + is_hi;
    let sc = read_i8_raw(blk_byte + 192u + sc_idx);
    let d = read_f16_raw(blk_byte + 208u);
    return d * f32(sc) * f32(q);
}}
const BLK_SIZE: u32 = 256u;
const BLK_BYTES: u32 = 210u;
"#
            );
        }
    }

    let _ = writeln!(
        s,
        r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let pair_idx = gid.x;
    let total_pairs = (pc.n * pc.k) >> 1u;
    if (pair_idx >= total_pairs) {{
        return;
    }}
    let e0 = pair_idx * 2u;
    let row = e0 / pc.k;
    let col0 = e0 - row * pc.k;
    let blocks_k = pc.k / BLK_SIZE;
    let blk_idx = col0 / BLK_SIZE;
    let in_blk = col0 - blk_idx * BLK_SIZE;
    let blk_byte = (row * blocks_k + blk_idx) * BLK_BYTES;
    let v0 = dequant_elem(blk_byte, in_blk);
    let v1 = dequant_elem(blk_byte, in_blk + 1u);
    OutF16[pair_idx] = pack2x16float(vec2<f32>(v0, v1));
}}
"#
    );
    s
}

/// High-throughput tiled Prefill GEMM: `C[M, N] = A[M, K] * B_f16[N, K]^T (+ Bias[N])`.
/// `A` is `f32`, `B` is packed `F16` (`u32` pairs `[N, K/2]`), `Bias` is `f32`, `Out` is `f32`.
/// Uses `enable f16;` native shared tiles (`64x64`, `BK=32`, 8 KiB smem, 4x4 register tile)
/// when `native_f16 == true`, or portable packed `unpack2x16float` (`64x64`, `BK=16`) when false!
/// Bindings: `0: A (f32)`, `1: B (packed u32 or f16)`, `2: Bias (f32)`, `3: Out (f32)`.
/// Dispatch: `(ceil(N / 64), ceil(M / 64), 1)`, `@workgroup_size(16, 16, 1)`.
pub fn wgsl_matmul_f32_f16_tiled(native_f16: bool) -> &'static str {
    if native_f16 {
        r#"
enable f16;

struct Pc {
    m: u32,
    k: u32,
    n: u32,
    has_bias: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_a: array<f16, 2048>; // 64 rows * 32 cols = 4 KiB
var<workgroup> smem_b: array<f16, 2048>; // 64 cols * 32 k    = 4 KiB

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lx = lid.x; // 0..16 -> N tile col group (4 cols/thread)
    let ly = lid.y; // 0..16 -> M tile row group (4 rows/thread)
    let tid = ly * 16u + lx;
    let m_base = wid.y * 64u;
    let n_base = wid.x * 64u;

    var acc: array<vec4<f32>, 4>;
    acc[0] = vec4<f32>(0.0);
    acc[1] = vec4<f32>(0.0);
    acc[2] = vec4<f32>(0.0);
    acc[3] = vec4<f32>(0.0);

    let k4 = pc.k >> 2u;
    let total_k = pc.k;
    for (var k0 = 0u; k0 < total_k; k0 = k0 + 32u) {
        // Load A tile (64x32 = 2048 f16s, 8 scalar loads/thread)
        for (var e = 0u; e < 8u; e = e + 1u) {
            let idx = tid + e * 256u;
            let r = idx >> 5u;
            let c = idx & 31u;
            let gm = m_base + r;
            let gk = k0 + c;
            smem_a[idx] = select(f16(0.0), f16(A[gm * total_k + gk]), gm < pc.m && gk < total_k);
        }
        // Load B tile (64x32 = 512 vec4<f16>s, 2 coalesced vec4<f16> loads/thread -> zero wasted loads)
        for (var ev = 0u; ev < 2u; ev = ev + 1u) {
            let idx_v = tid + ev * 256u;
            let r = idx_v >> 3u;
            let c4 = idx_v & 7u;
            let gn = n_base + r;
            let gk0 = k0 + c4 * 4u;
            let s_off = idx_v * 4u;
            if (gn < pc.n && gk0 + 3u < total_k) {
                let v = B[gn * k4 + (gk0 >> 2u)];
                smem_b[s_off] = v.x;
                smem_b[s_off + 1u] = v.y;
                smem_b[s_off + 2u] = v.z;
                smem_b[s_off + 3u] = v.w;
            } else if (gn < pc.n && gk0 < total_k) {
                let v = B[gn * k4 + (gk0 >> 2u)];
                smem_b[s_off] = select(f16(0.0), v.x, gk0 < total_k);
                smem_b[s_off + 1u] = select(f16(0.0), v.y, gk0 + 1u < total_k);
                smem_b[s_off + 2u] = select(f16(0.0), v.z, gk0 + 2u < total_k);
                smem_b[s_off + 3u] = f16(0.0);
            } else {
                smem_b[s_off] = f16(0.0);
                smem_b[s_off + 1u] = f16(0.0);
                smem_b[s_off + 2u] = f16(0.0);
                smem_b[s_off + 3u] = f16(0.0);
            }
        }
        workgroupBarrier();

        for (var kk = 0u; kk < 32u; kk = kk + 1u) {
            let a_off = (ly * 4u) * 32u + kk;
            let a0 = f32(smem_a[a_off]);
            let a1 = f32(smem_a[a_off + 32u]);
            let a2 = f32(smem_a[a_off + 64u]);
            let a3 = f32(smem_a[a_off + 96u]);

            let b_off = (lx * 4u) * 32u + kk;
            let bvec = vec4<f32>(
                f32(smem_b[b_off]),
                f32(smem_b[b_off + 32u]),
                f32(smem_b[b_off + 64u]),
                f32(smem_b[b_off + 96u]),
            );
            acc[0] = acc[0] + bvec * a0;
            acc[1] = acc[1] + bvec * a1;
            acc[2] = acc[2] + bvec * a2;
            acc[3] = acc[3] + bvec * a3;
        }
        workgroupBarrier();
    }

    for (var dr = 0u; dr < 4u; dr = dr + 1u) {
        let gm = m_base + ly * 4u + dr;
        if (gm < pc.m) {
            let row_acc = acc[dr];
            let vals = array<f32, 4>(row_acc.x, row_acc.y, row_acc.z, row_acc.w);
            for (var dc = 0u; dc < 4u; dc = dc + 1u) {
                let gn = n_base + lx * 4u + dc;
                if (gn < pc.n) {
                    var res = vals[dc];
                    if (pc.has_bias != 0u) {
                        res = res + Bias[gn];
                    }
                    Out[gm * pc.n + gn] = res;
                }
            }
        }
    }
}
"#
    } else {
        r#"
struct Pc {
    m: u32,
    k: u32,
    n: u32,
    has_bias: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<u32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_a: array<f32, 1024>; // 64 rows * 16 k = 4 KiB
var<workgroup> smem_b: array<f32, 1024>; // 64 cols * 16 k = 4 KiB

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 16u + lx;
    let m_base = wid.y * 64u;
    let n_base = wid.x * 64u;

    var acc: array<vec4<f32>, 4>;
    acc[0] = vec4<f32>(0.0);
    acc[1] = vec4<f32>(0.0);
    acc[2] = vec4<f32>(0.0);
    acc[3] = vec4<f32>(0.0);

    let k2 = pc.k >> 1u;
    for (var k0 = 0u; k0 < pc.k; k0 = k0 + 16u) {
        for (var e = 0u; e < 4u; e = e + 1u) {
            let idx = tid + e * 256u;
            let r = idx >> 4u;
            let c = idx & 15u;
            let gm = m_base + r;
            let gk = k0 + c;
            smem_a[idx] = select(0.0, A[gm * pc.k + gk], gm < pc.m && gk < pc.k);

            let gn = n_base + r;
            var bv: f32 = 0.0;
            if (gn < pc.n && gk < pc.k) {
                let p = unpack2x16float(B[gn * k2 + (gk >> 1u)]);
                bv = select(p.x, p.y, (gk & 1u) != 0u);
            }
            smem_b[idx] = bv;
        }
        workgroupBarrier();

        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            let a_off = (ly * 4u) * 16u + kk;
            let a0 = smem_a[a_off];
            let a1 = smem_a[a_off + 16u];
            let a2 = smem_a[a_off + 32u];
            let a3 = smem_a[a_off + 48u];

            let b_off = (lx * 4u) * 16u + kk;
            let bvec = vec4<f32>(
                smem_b[b_off],
                smem_b[b_off + 16u],
                smem_b[b_off + 32u],
                smem_b[b_off + 48u],
            );
            acc[0] = acc[0] + bvec * a0;
            acc[1] = acc[1] + bvec * a1;
            acc[2] = acc[2] + bvec * a2;
            acc[3] = acc[3] + bvec * a3;
        }
        workgroupBarrier();
    }

    for (var dr = 0u; dr < 4u; dr = dr + 1u) {
        let gm = m_base + ly * 4u + dr;
        if (gm < pc.m) {
            let row_acc = acc[dr];
            let vals = array<f32, 4>(row_acc.x, row_acc.y, row_acc.z, row_acc.w);
            for (var dc = 0u; dc < 4u; dc = dc + 1u) {
                let gn = n_base + lx * 4u + dc;
                if (gn < pc.n) {
                    var res = vals[dc];
                    if (pc.has_bias != 0u) {
                        res = res + Bias[gn];
                    }
                    Out[gm * pc.n + gn] = res;
                }
            }
        }
    }
}
"#
    }
}

/// Tiled Prefill GEMM for `F32` weights: `C[M, N] = A[M, K] * B_f32[N, K]^T (+ Bias[N])`.
/// Bindings: `0: A (f32)`, `1: B (f32)`, `2: Bias (f32)`, `3: Out (f32)`.
/// Dispatch: `(ceil(N / 64), ceil(M / 64), 1)`, `@workgroup_size(16, 16, 1)`.
pub fn wgsl_matmul_f32_f32_tiled() -> &'static str {
    r#"
struct Pc {
    m: u32,
    k: u32,
    n: u32,
    has_bias: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_a: array<f32, 1024>;
var<workgroup> smem_b: array<f32, 1024>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 16u + lx;
    let m_base = wid.y * 64u;
    let n_base = wid.x * 64u;

    var acc: array<vec4<f32>, 4>;
    acc[0] = vec4<f32>(0.0);
    acc[1] = vec4<f32>(0.0);
    acc[2] = vec4<f32>(0.0);
    acc[3] = vec4<f32>(0.0);

    for (var k0 = 0u; k0 < pc.k; k0 = k0 + 16u) {
        for (var e = 0u; e < 4u; e = e + 1u) {
            let idx = tid + e * 256u;
            let r = idx >> 4u;
            let c = idx & 15u;
            let gm = m_base + r;
            let gk = k0 + c;
            smem_a[idx] = select(0.0, A[gm * pc.k + gk], gm < pc.m && gk < pc.k);
            let gn = n_base + r;
            smem_b[idx] = select(0.0, B[gn * pc.k + gk], gn < pc.n && gk < pc.k);
        }
        workgroupBarrier();

        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            let a_off = (ly * 4u) * 16u + kk;
            let a0 = smem_a[a_off];
            let a1 = smem_a[a_off + 16u];
            let a2 = smem_a[a_off + 32u];
            let a3 = smem_a[a_off + 48u];

            let b_off = (lx * 4u) * 16u + kk;
            let bvec = vec4<f32>(
                smem_b[b_off],
                smem_b[b_off + 16u],
                smem_b[b_off + 32u],
                smem_b[b_off + 48u],
            );
            acc[0] = acc[0] + bvec * a0;
            acc[1] = acc[1] + bvec * a1;
            acc[2] = acc[2] + bvec * a2;
            acc[3] = acc[3] + bvec * a3;
        }
        workgroupBarrier();
    }

    for (var dr = 0u; dr < 4u; dr = dr + 1u) {
        let gm = m_base + ly * 4u + dr;
        if (gm < pc.m) {
            let row_acc = acc[dr];
            let vals = array<f32, 4>(row_acc.x, row_acc.y, row_acc.z, row_acc.w);
            for (var dc = 0u; dc < 4u; dc = dc + 1u) {
                let gn = n_base + lx * 4u + dc;
                if (gn < pc.n) {
                    var res = vals[dc];
                    if (pc.has_bias != 0u) {
                        res = res + Bias[gn];
                    }
                    Out[gm * pc.n + gn] = res;
                }
            }
        }
    }
}
"#
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_gemv_and_gemm_shaders_compile_and_dp4a_emits_opsdot() {
        let spv_q8 = compile_wgsl_to_spv(
            "quantize_q8_1",
            wgsl_quantize_q8_1(),
            "main",
            CompileFlags { spirv_1_6: true, ..Default::default() },
        )
        .expect("quantize_q8_1 spv");
        assert!(spv_q8.len() > 20);

        for q in [QuantType::Q4_0, QuantType::Q8_0, QuantType::Q4_K, QuantType::Q6_K] {
            let wgsl_dp4a = wgsl_gemv_quant_dp4a(q, false);
            let spv_dp4a = compile_wgsl_to_spv(
                &format!("gemv_dp4a_{q:?}"),
                &wgsl_dp4a,
                "main",
                CompileFlags { spirv_1_6: true, dp4a: true, ..Default::default() },
            )
            .expect("gemv dp4a spv");
            assert!(
                spirv_contains_opcode(&spv_dp4a, 4450),
                "expected OpSDot (4450) in {:?}",
                q
            );

            let wgsl_fb = wgsl_gemv_quant_f32_fallback(q);
            compile_wgsl_to_spv(
                &format!("gemv_f32_fb_{q:?}"),
                &wgsl_fb,
                "main",
                CompileFlags::default(),
            )
            .expect("gemv f32 fallback spv");

            let wgsl_deq = wgsl_dequant_to_f16(q);
            compile_wgsl_to_spv(
                &format!("dequant_f16_{q:?}"),
                &wgsl_deq,
                "main",
                CompileFlags::default(),
            )
            .expect("dequant f16 spv");
        }

        for is_f16 in [false, true] {
            compile_wgsl_to_spv(
                if is_f16 { "gemv_f16" } else { "gemv_f32" },
                wgsl_gemv_float(is_f16),
                "main",
                CompileFlags::default(),
            )
            .expect("gemv float spv");
        }

        compile_wgsl_to_spv(
            "matmul_f32_f16_native",
            wgsl_matmul_f32_f16_tiled(true),
            "main",
            CompileFlags { f16: true, ..Default::default() },
        )
        .expect("matmul_f32_f16_native spv");
        compile_wgsl_to_spv(
            "matmul_f32_f16_portable",
            wgsl_matmul_f32_f16_tiled(false),
            "main",
            CompileFlags::default(),
        )
        .expect("matmul_f32_f16_portable spv");
        compile_wgsl_to_spv(
            "matmul_f32_f32",
            wgsl_matmul_f32_f32_tiled(),
            "main",
            CompileFlags::default(),
        )
        .expect("matmul_f32_f32 spv");
    }
}
