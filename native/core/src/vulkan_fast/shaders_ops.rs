//! Bare-metal WGSL compute shaders for LLM tensor/attention/norm/argmax ops in `vulkan_fast`.

use std::fmt::Write as _;

/// Token embedding lookup (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) with scale.
/// Format codes: `0=F32, 1=F16, 2=BF16, 3=Q4_0, 4=Q8_0, 5=Q4_K, 6=Q6_K`.
/// Bindings: `0: Tokens (u32)`, `1: Table (u32)`, `2: Out (f32)`.
/// Dispatch: `(ceil(M * hidden / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_embedding() -> &'static str {
    r#"
struct Pc {
    m: u32,
    hidden: u32,
    format: u32,
    scale: f32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Tokens: array<u32>;
@group(0) @binding(1) var<storage, read> Table: array<u32>;
@group(0) @binding(2) var<storage, read_write> Out: array<f32>;

fn read_u8_t(byte_off: u32) -> u32 {
    return (Table[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn read_i8_t(byte_off: u32) -> i32 {
    let u = read_u8_t(byte_off);
    return select(i32(u), i32(u) - 256, u >= 128u);
}

fn read_u16_t(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    let rem = byte_off & 3u;
    return select(Table[w] & 0xFFFFu, Table[w] >> 16u, rem != 0u);
}

fn f16_bits(bits: u32) -> f32 {
    return unpack2x16float(bits & 0xFFFFu).x;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = pc.m * pc.hidden;
    if (idx >= total) {
        return;
    }
    let m_idx = idx / pc.hidden;
    let col = idx - m_idx * pc.hidden;
    let tok = Tokens[m_idx];
    var val: f32 = 0.0;

    if (pc.format == 0u) {
        val = bitcast<f32>(Table[tok * pc.hidden + col]);
    } else if (pc.format == 1u) {
        let lin = tok * pc.hidden + col;
        let w = Table[lin >> 1u];
        let p = unpack2x16float(w);
        val = select(p.x, p.y, (lin & 1u) != 0u);
    } else if (pc.format == 2u) {
        let lin = tok * pc.hidden + col;
        let w = Table[lin >> 1u];
        let half = select(w & 0xFFFFu, w >> 16u, (lin & 1u) != 0u);
        val = bitcast<f32>(half << 16u);
    } else if (pc.format == 3u) {
        let blks = pc.hidden >> 5u;
        let blk = col >> 5u;
        let elem = col & 31u;
        let blk_byte = (tok * blks + blk) * 18u;
        let d = f16_bits(read_u16_t(blk_byte));
        let q_byte = read_u8_t(blk_byte + 2u + (elem & 15u));
        let nib = select(q_byte & 0x0Fu, q_byte >> 4u, elem >= 16u);
        val = (f32(nib) - 8.0) * d;
    } else if (pc.format == 4u) {
        let blks = pc.hidden >> 5u;
        let blk = col >> 5u;
        let elem = col & 31u;
        let blk_byte = (tok * blks + blk) * 34u;
        let d = f16_bits(read_u16_t(blk_byte));
        val = f32(read_i8_t(blk_byte + 2u + elem)) * d;
    } else if (pc.format == 5u) {
        let blks = pc.hidden >> 8u;
        let blk = col >> 8u;
        let elem = col & 255u;
        let blk_byte = (tok * blks + blk) * 144u;
        let d = f16_bits(read_u16_t(blk_byte));
        let dmin = f16_bits(read_u16_t(blk_byte + 2u));
        let c = elem >> 6u;
        let rem64 = elem & 63u;
        let hi_half = rem64 >> 5u;
        let l = rem64 & 31u;
        let sub = c * 2u + hi_half;
        let sc_base = blk_byte + 4u;
        var sc: u32;
        var mn: u32;
        if (sub < 4u) {
            sc = read_u8_t(sc_base + sub) & 63u;
            mn = read_u8_t(sc_base + sub + 4u) & 63u;
        } else {
            let bh = read_u8_t(sc_base + sub + 4u);
            sc = (bh & 0x0Fu) | ((read_u8_t(sc_base + sub - 4u) >> 6u) << 4u);
            mn = (bh >> 4u) | ((read_u8_t(sc_base + sub) >> 6u) << 4u);
        }
        let qb = read_u8_t(blk_byte + 16u + c * 32u + l);
        let q = select(qb & 0x0Fu, qb >> 4u, hi_half != 0u);
        val = d * f32(sc) * f32(q) - dmin * f32(mn);
    } else if (pc.format == 6u) {
        let blks = pc.hidden >> 8u;
        let blk = col >> 8u;
        let elem = col & 255u;
        let blk_byte = (tok * blks + blk) * 210u;
        let half = elem >> 7u;
        let in_half = elem & 127u;
        let group = in_half >> 5u;
        let l = in_half & 31u;
        let is_hi = l >> 4u;
        let ql_byte = read_u8_t(blk_byte + half * 64u + select(0u, 32u, (group & 1u) != 0u) + l);
        let ql_nib = select(ql_byte & 0x0Fu, ql_byte >> 4u, group >= 2u);
        let qh_byte = read_u8_t(blk_byte + 128u + half * 32u + l);
        let qh_bits = (qh_byte >> (group * 2u)) & 3u;
        let q = i32(ql_nib | (qh_bits << 4u)) - 32;
        let sc = read_i8_t(blk_byte + 192u + half * 8u + group * 2u + is_hi);
        let d = f16_bits(read_u16_t(blk_byte + 208u));
        val = d * f32(sc) * f32(q);
    }

    Out[idx] = val * pc.scale;
}
"#
}

/// RMSNorm across `[M, D]` (`Out[r, c] = X[r, c] * rsqrt(mean(X[r]^2) + eps) * (W[c] + w_offset)`).
/// Bindings: `0: X (f32)`, `1: W (f32)`, `2: Out (f32)`.
/// Dispatch: `(M, 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_rms_norm() -> &'static str {
    r#"
struct Pc {
    m: u32,
    d: u32,
    eps: f32,
    w_offset: f32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> Out: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let row = wid.x;
    if (row >= pc.m) {
        return;
    }
    let base = row * pc.d;
    var s2: f32 = 0.0;
    for (var i = tid; i < pc.d; i = i + 256u) {
        let v = X[base + i];
        s2 = s2 + v * v;
    }
    smem[tid] = s2;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            smem[tid] = smem[tid] + smem[tid + s];
        }
        workgroupBarrier();
    }

    let inv_rms = inverseSqrt(smem[0] / f32(pc.d) + pc.eps);
    for (var i = tid; i < pc.d; i = i + 256u) {
        Out[base + i] = X[base + i] * inv_rms * (W[i] + pc.w_offset);
    }
}
"#
}

/// Fused Residual Add + RMSNorm: `X_inout[r, c] += Res[r, c]; Out[r, c] = rms_norm(X_inout, W)`.
/// Bindings: `0: X_inout (f32)`, `1: Res (f32)`, `2: W (f32)`, `3: Out (f32)`.
/// Dispatch: `(M, 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_residual_rms_norm() -> &'static str {
    r#"
struct Pc {
    m: u32,
    d: u32,
    eps: f32,
    w_offset: f32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> Res: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let row = wid.x;
    if (row >= pc.m) {
        return;
    }
    let base = row * pc.d;
    var s2: f32 = 0.0;
    for (var i = tid; i < pc.d; i = i + 256u) {
        let v = X[base + i] + Res[base + i];
        X[base + i] = v;
        s2 = s2 + v * v;
    }
    smem[tid] = s2;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            smem[tid] = smem[tid] + smem[tid + s];
        }
        workgroupBarrier();
    }

    let inv_rms = inverseSqrt(smem[0] / f32(pc.d) + pc.eps);
    for (var i = tid; i < pc.d; i = i + 256u) {
        Out[base + i] = X[base + i] * inv_rms * (W[i] + pc.w_offset);
    }
}
"#
}

/// Rotary Position Embedding (in-place on `[M, H * D_h]`, supports NeoX & Interleaved pairs).
/// Bindings: `0: X (f32 read_write)`.
/// Dispatch: `(ceil(M * H * (rope_dim / 2) / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_rope() -> &'static str {
    r#"
struct Pc {
    m: u32,
    heads: u32,
    head_dim: u32,
    rope_dim: u32,
    pos_offset: u32,
    theta: f32,
    interleaved: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_rope = pc.rope_dim >> 1u;
    let total = pc.m * pc.heads * half_rope;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let per_tok = pc.heads * half_rope;
    let m_idx = idx / per_tok;
    let rem = idx - m_idx * per_tok;
    let h_idx = rem / half_rope;
    let p_idx = rem - h_idx * half_rope;

    let pos = f32(pc.pos_offset + m_idx);
    let freq = 1.0 / pow(pc.theta, f32(2u * p_idx) / f32(pc.rope_dim));
    let angle = pos * freq;
    let c = cos(angle);
    let s = sin(angle);

    let head_base = (m_idx * pc.heads + h_idx) * pc.head_dim;
    let i0 = head_base + select(p_idx, 2u * p_idx, pc.interleaved != 0u);
    let i1 = head_base + select(p_idx + half_rope, 2u * p_idx + 1u, pc.interleaved != 0u);

    let x0 = X[i0];
    let x1 = X[i1];
    X[i0] = x0 * c - x1 * s;
    X[i1] = x0 * s + x1 * c;
}
"#
}

/// Fused K & V append: copies `[M, H_kv * D_h]` into `[H_kv, max_seq, D_h]` starting at `pos`.
/// Works cleanly for both `F16` (`u32` pairs) and `F32` caches!
/// Bindings: `0: K_in (f32)`, `1: V_in (f32)`, `2: K_cache (u32 or f32)`, `3: V_cache (u32 or f32)`.
/// Dispatch:
/// - `F16`: `(ceil(M * H_kv * (D_h / 2) / 256), 1, 1)`
/// - `F32`: `(ceil(M * H_kv * D_h / 256), 1, 1)`
pub fn wgsl_kv_append(is_f16: bool) -> &'static str {
    if is_f16 {
        r#"
struct Pc {
    m: u32,
    h_kv: u32,
    head_dim: u32,
    max_seq: u32,
    pos_start: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> K_in: array<f32>;
@group(0) @binding(1) var<storage, read> V_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> K_cache: array<u32>;
@group(0) @binding(3) var<storage, read_write> V_cache: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let hd2 = pc.head_dim >> 1u;
    let total = pc.m * pc.h_kv * hd2;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let per_tok = pc.h_kv * hd2;
    let t = idx / per_tok;
    let rem = idx - t * per_tok;
    let h = rem / hd2;
    let p = rem - h * hd2;

    let src0 = (t * pc.h_kv + h) * pc.head_dim + p * 2u;
    let dst = (h * pc.max_seq + pc.pos_start + t) * hd2 + p;
    K_cache[dst] = pack2x16float(vec2<f32>(K_in[src0], K_in[src0 + 1u]));
    V_cache[dst] = pack2x16float(vec2<f32>(V_in[src0], V_in[src0 + 1u]));
}
"#
    } else {
        r#"
struct Pc {
    m: u32,
    h_kv: u32,
    head_dim: u32,
    max_seq: u32,
    pos_start: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> K_in: array<f32>;
@group(0) @binding(1) var<storage, read> V_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> K_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> V_cache: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = pc.m * pc.h_kv * pc.head_dim;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let per_tok = pc.h_kv * pc.head_dim;
    let t = idx / per_tok;
    let rem = idx - t * per_tok;
    let h = rem / pc.head_dim;
    let d = rem - h * pc.head_dim;

    let dst = (h * pc.max_seq + pc.pos_start + t) * pc.head_dim + d;
    K_cache[dst] = K_in[idx];
    V_cache[dst] = V_in[idx];
}
"#
    }
}

/// Single-pass online-softmax GQA Decode Attention (`M = 1`) and FlashAttention Prefill (`M >= 1`).
/// Bindings: `0: Q [M, H_q * D_h] (f32)`, `1: K_cache`, `2: V_cache`, `3: Out [M, H_q * D_h] (f32)`.
/// Dispatch: `(h_q, m, 1)`, `@workgroup_size(64, 1, 1)`.
/// Supports `D_h <= 256`, `F16` (`u32` packed) or `F32` KV cache, `sliding_window`, `softcap`, causal masking!
pub fn wgsl_attention_online_softmax(is_f16_kv: bool) -> String {
    let kv_read = if is_f16_kv {
        r#"
@group(0) @binding(1) var<storage, read> K_cache: array<u32>;
@group(0) @binding(2) var<storage, read> V_cache: array<u32>;

fn load_kv_k(h: u32, t: u32, d: u32) -> f32 {
    let hd2 = pc.head_dim >> 1u;
    let idx = (h * pc.max_seq + t) * hd2 + (d >> 1u);
    let p = unpack2x16float(K_cache[idx]);
    return select(p.x, p.y, (d & 1u) != 0u);
}

fn load_kv_v(h: u32, t: u32, d: u32) -> f32 {
    let hd2 = pc.head_dim >> 1u;
    let idx = (h * pc.max_seq + t) * hd2 + (d >> 1u);
    let p = unpack2x16float(V_cache[idx]);
    return select(p.x, p.y, (d & 1u) != 0u);
}
"#
    } else {
        r#"
@group(0) @binding(1) var<storage, read> K_cache: array<f32>;
@group(0) @binding(2) var<storage, read> V_cache: array<f32>;

fn load_kv_k(h: u32, t: u32, d: u32) -> f32 {
    return K_cache[(h * pc.max_seq + t) * pc.head_dim + d];
}

fn load_kv_v(h: u32, t: u32, d: u32) -> f32 {
    return V_cache[(h * pc.max_seq + t) * pc.head_dim + d];
}
"#
    };

    let mut s = String::new();
    let _ = writeln!(
        s,
        r#"
struct Pc {{
    m: u32,
    h_q: u32,
    h_kv: u32,
    head_dim: u32,
    max_seq: u32,
    kv_start_pos: u32,
    sliding_window: u32,
    scale: f32,
    softcap: f32,
}}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Q: array<f32>;
{kv_read}
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_qk: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tid = lid.x;
    let q_head = wid.x;
    let q_row = wid.y;
    if (q_head >= pc.h_q || q_row >= pc.m) {{
        return;
    }}

    let ratio = pc.h_q / pc.h_kv;
    let kv_head = q_head / ratio;
    let kv_end = pc.kv_start_pos + q_row + 1u;
    var kv_begin: u32 = 0u;
    if (pc.sliding_window > 0u && kv_end > pc.sliding_window) {{
        kv_begin = kv_end - pc.sliding_window;
    }}

    let q_base = (q_row * pc.h_q + q_head) * pc.head_dim;
    var q_reg = vec4<f32>(0.0);
    if (tid < pc.head_dim) {{ q_reg.x = Q[q_base + tid]; }}
    if (tid + 64u < pc.head_dim) {{ q_reg.y = Q[q_base + tid + 64u]; }}
    if (tid + 128u < pc.head_dim) {{ q_reg.z = Q[q_base + tid + 128u]; }}
    if (tid + 192u < pc.head_dim) {{ q_reg.w = Q[q_base + tid + 192u]; }}

    var m_state: f32 = -1.0e30;
    var l_state: f32 = 0.0;
    var acc = vec4<f32>(0.0);

    for (var t = kv_begin; t < kv_end; t = t + 1u) {{
        var qk_part: f32 = 0.0;
        if (tid < pc.head_dim) {{ qk_part = qk_part + q_reg.x * load_kv_k(kv_head, t, tid); }}
        if (tid + 64u < pc.head_dim) {{ qk_part = qk_part + q_reg.y * load_kv_k(kv_head, t, tid + 64u); }}
        if (tid + 128u < pc.head_dim) {{ qk_part = qk_part + q_reg.z * load_kv_k(kv_head, t, tid + 128u); }}
        if (tid + 192u < pc.head_dim) {{ qk_part = qk_part + q_reg.w * load_kv_k(kv_head, t, tid + 192u); }}

        smem_qk[tid] = qk_part;
        workgroupBarrier();
        if (tid < 32u) {{ smem_qk[tid] = smem_qk[tid] + smem_qk[tid + 32u]; }}
        workgroupBarrier();
        if (tid < 16u) {{ smem_qk[tid] = smem_qk[tid] + smem_qk[tid + 16u]; }}
        workgroupBarrier();
        if (tid < 8u) {{ smem_qk[tid] = smem_qk[tid] + smem_qk[tid + 8u]; }}
        workgroupBarrier();
        if (tid < 4u) {{ smem_qk[tid] = smem_qk[tid] + smem_qk[tid + 4u]; }}
        workgroupBarrier();
        if (tid < 2u) {{ smem_qk[tid] = smem_qk[tid] + smem_qk[tid + 2u]; }}
        workgroupBarrier();

        var score = (smem_qk[0] + smem_qk[1]) * pc.scale;
        workgroupBarrier();
        if (pc.softcap > 0.0) {{
            score = pc.softcap * tanh(score / pc.softcap);
        }}

        let m_new = max(m_state, score);
        let alpha = exp(m_state - m_new);
        let p = exp(score - m_new);
        l_state = l_state * alpha + p;
        m_state = m_new;

        if (tid < pc.head_dim) {{ acc.x = acc.x * alpha + p * load_kv_v(kv_head, t, tid); }}
        if (tid + 64u < pc.head_dim) {{ acc.y = acc.y * alpha + p * load_kv_v(kv_head, t, tid + 64u); }}
        if (tid + 128u < pc.head_dim) {{ acc.z = acc.z * alpha + p * load_kv_v(kv_head, t, tid + 128u); }}
        if (tid + 192u < pc.head_dim) {{ acc.w = acc.w * alpha + p * load_kv_v(kv_head, t, tid + 192u); }}
    }}

    let inv_l = select(0.0, 1.0 / l_state, l_state > 0.0);
    if (tid < pc.head_dim) {{ Out[q_base + tid] = acc.x * inv_l; }}
    if (tid + 64u < pc.head_dim) {{ Out[q_base + tid + 64u] = acc.y * inv_l; }}
    if (tid + 128u < pc.head_dim) {{ Out[q_base + tid + 128u] = acc.z * inv_l; }}
    if (tid + 192u < pc.head_dim) {{ Out[q_base + tid + 192u] = acc.w * inv_l; }}
}}
"#
    );
    s
}

/// Fused SwiGLU / GeGLU on a merged `[M, 2 * I]` Gate+Up buffer -> `Out[M, I]`.
/// Bindings: `0: GateUp (f32)`, `1: Out (f32)`.
/// Dispatch: `(ceil(M * I / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_gated_act_mul_split() -> &'static str {
    r#"
struct Pc {
    m: u32,
    inter: u32,
    is_geglu: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> GateUp: array<f32>;
@group(0) @binding(1) var<storage, read_write> Out: array<f32>;

fn act_fn(x: f32) -> f32 {
    if (pc.is_geglu != 0u) {
        let k = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        return 0.5 * x * (1.0 + tanh(k));
    }
    return x / (1.0 + exp(-x));
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = pc.m * pc.inter;
    if (idx >= total) {
        return;
    }
    let row = idx / pc.inter;
    let col = idx - row * pc.inter;
    let base = row * (pc.inter * 2u);
    let g = GateUp[base + col];
    let u = GateUp[base + pc.inter + col];
    Out[idx] = act_fn(g) * u;
}
"#
}

/// Fused SwiGLU / GeGLU on separate `[M, I]` Gate and Up buffers -> `Out[M, I]`.
/// Bindings: `0: Gate (f32)`, `1: Up (f32)`, `2: Out (f32)`.
/// Dispatch: `(ceil(M * I / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_gated_act_mul_sep() -> &'static str {
    r#"
struct Pc {
    m: u32,
    inter: u32,
    is_geglu: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Gate: array<f32>;
@group(0) @binding(1) var<storage, read> Up: array<f32>;
@group(0) @binding(2) var<storage, read_write> Out: array<f32>;

fn act_fn(x: f32) -> f32 {
    if (pc.is_geglu != 0u) {
        let k = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        return 0.5 * x * (1.0 + tanh(k));
    }
    return x / (1.0 + exp(-x));
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= pc.m * pc.inter) {
        return;
    }
    Out[idx] = act_fn(Gate[idx]) * Up[idx];
}
"#
}

/// Splits merged `[M, q_dim + 2 * kv_dim]` buffer into contiguous `Q`, `K`, `V`.
/// Bindings: `0: Qkv (f32)`, `1: Q (f32)`, `2: K (f32)`, `3: V (f32)`.
/// Dispatch: `(ceil(M * (q_dim + 2 * kv_dim) / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_split_qkv() -> &'static str {
    r#"
struct Pc {
    m: u32,
    q_dim: u32,
    kv_dim: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> Q: array<f32>;
@group(0) @binding(2) var<storage, read_write> K: array<f32>;
@group(0) @binding(3) var<storage, read_write> V: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_dim = pc.q_dim + 2u * pc.kv_dim;
    let idx = gid.x;
    if (idx >= pc.m * total_dim) {
        return;
    }
    let row = idx / total_dim;
    let col = idx - row * total_dim;
    let val = Qkv[idx];
    if (col < pc.q_dim) {
        Q[row * pc.q_dim + col] = val;
    } else if (col < pc.q_dim + pc.kv_dim) {
        K[row * pc.kv_dim + (col - pc.q_dim)] = val;
    } else {
        V[row * pc.kv_dim + (col - pc.q_dim - pc.kv_dim)] = val;
    }
}
"#
}

/// In-place residual add: `A[i] = A[i] + B[i]`.
/// Bindings: `0: A (f32 read_write)`, `1: B (f32 read)`.
/// Dispatch: `(ceil(n / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_add_in_place() -> &'static str {
    r#"
struct Pc {
    n: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read_write> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < pc.n) {
        A[i] = A[i] + B[i];
    }
}
"#
}

/// In-place logit softcapping: `X[i] = softcap * tanh(X[i] / softcap)`.
/// Bindings: `0: X (f32 read_write)`.
/// Dispatch: `(ceil(n / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_softcap_tanh() -> &'static str {
    r#"
struct Pc {
    n: u32,
    softcap: f32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < pc.n) {
        X[i] = pc.softcap * tanh(X[i] / pc.softcap);
    }
}
"#
}

/// Converts `[n]` `f32` tensor into packed `F16` (`n / 2` `u32` words) for Tensor Core GEMM.
/// Bindings: `0: Src (f32)`, `1: DstF16 (u32)`.
/// Dispatch: `(ceil((n / 2) / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_cast_f32_to_f16() -> &'static str {
    r#"
struct Pc {
    n_pairs: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Src: array<f32>;
@group(0) @binding(1) var<storage, read_write> DstF16: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= pc.n_pairs) {
        return;
    }
    let idx = p * 2u;
    DstF16[p] = pack2x16float(vec2<f32>(Src[idx], Src[idx + 1u]));
}
"#
}

/// Parallel GPU Argmax Stage 1: reduces `[N]` `f32` logits into `num_groups` partial `(val, idx)`.
/// Bindings: `0: Logits (f32)`, `1: PartialVals (f32)`, `2: PartialIdxs (u32)`.
/// Dispatch: `(num_groups, 1, 1)`, `@workgroup_size(256, 1, 1)` where `num_groups <= 256`.
pub fn wgsl_argmax_stage1() -> &'static str {
    r#"
struct Pc {
    n: u32,
    num_groups: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> PartialVals: array<f32>;
@group(0) @binding(2) var<storage, read_write> PartialIdxs: array<u32>;

var<workgroup> smem_val: array<f32, 256>;
var<workgroup> smem_idx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let stride = pc.num_groups * 256u;
    var best_v: f32 = -3.4028234e38;
    var best_i: u32 = 0u;
    var has_any: bool = false;

    for (var i = wid.x * 256u + tid; i < pc.n; i = i + stride) {
        let v = Logits[i];
        if (!has_any || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
            has_any = true;
        }
    }

    smem_val[tid] = best_v;
    smem_idx[tid] = best_i;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            let rv = smem_val[tid + s];
            let ri = smem_idx[tid + s];
            let lv = smem_val[tid];
            let li = smem_idx[tid];
            if (rv > lv || (rv == lv && ri < li)) {
                smem_val[tid] = rv;
                smem_idx[tid] = ri;
            }
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        PartialVals[wid.x] = smem_val[0];
        PartialIdxs[wid.x] = smem_idx[0];
    }
}
"#
}

/// Parallel GPU Argmax Stage 2: reduces `num_groups` partials into 1 `u32` token ID!
/// Bindings: `0: PartialVals (f32)`, `1: PartialIdxs (u32)`, `2: OutTokenId (u32)`.
/// Dispatch: `(1, 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_argmax_stage2() -> &'static str {
    r#"
struct Pc {
    num_groups: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> PartialVals: array<f32>;
@group(0) @binding(1) var<storage, read> PartialIdxs: array<u32>;
@group(0) @binding(2) var<storage, read_write> OutTokenId: array<u32>;

var<workgroup> smem_val: array<f32, 256>;
var<workgroup> smem_idx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    if (tid < pc.num_groups) {
        smem_val[tid] = PartialVals[tid];
        smem_idx[tid] = PartialIdxs[tid];
    } else {
        smem_val[tid] = -3.4028234e38;
        smem_idx[tid] = 0xFFFFFFFFu;
    }
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            let rv = smem_val[tid + s];
            let ri = smem_idx[tid + s];
            let lv = smem_val[tid];
            let li = smem_idx[tid];
            if (rv > lv || (rv == lv && ri < li)) {
                smem_val[tid] = rv;
                smem_idx[tid] = ri;
            }
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        OutTokenId[0] = smem_idx[0];
    }
}
"#
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan_fast::shaders::{CompileFlags, compile_wgsl_to_spv};

    #[test]
    fn all_llm_op_shaders_compile_cleanly() {
        let flags = CompileFlags::default();
        let cases: &[(&str, &str)] = &[
            ("embedding", wgsl_embedding()),
            ("rms_norm", wgsl_rms_norm()),
            ("residual_rms_norm", wgsl_residual_rms_norm()),
            ("rope", wgsl_rope()),
            ("kv_append_f16", wgsl_kv_append(true)),
            ("kv_append_f32", wgsl_kv_append(false)),
            ("gated_act_mul_split", wgsl_gated_act_mul_split()),
            ("gated_act_mul_sep", wgsl_gated_act_mul_sep()),
            ("split_qkv", wgsl_split_qkv()),
            ("add_in_place", wgsl_add_in_place()),
            ("softcap_tanh", wgsl_softcap_tanh()),
            ("cast_f32_to_f16", wgsl_cast_f32_to_f16()),
            ("argmax_stage1", wgsl_argmax_stage1()),
            ("argmax_stage2", wgsl_argmax_stage2()),
        ];
        for (name, src) in cases {
            compile_wgsl_to_spv(name, src, "main", flags)
                .unwrap_or_else(|e| panic!("failed {name}: {e}"));
        }
        for is_f16 in [false, true] {
            let attn = wgsl_attention_online_softmax(is_f16);
            compile_wgsl_to_spv(
                if is_f16 { "attn_f16" } else { "attn_f32" },
                &attn,
                "main",
                flags,
            )
            .expect("attn spv");
        }
    }
}
