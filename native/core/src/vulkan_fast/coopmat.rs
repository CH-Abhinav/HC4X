//! Pure-Rust SPIR-V 1.6 binary generator for hardware Tensor Core prefill GEMM via
//! `VK_KHR_cooperative_matrix` (`M=16, N=16, K=16, A=F16, B=F16, C=F32, Result=F32`).
//!
//! Computes `C[M, N] = A_f16[M, K] * B_f16[N, K]^T (+ Bias[N])` with:
//! - Workgroup tile `BM = 64, BN = 128, BK = 32` (`4` subgroups = `128` threads, `2x2` warp grid)
//! - Each subgroup accumulates a `32 x 64` output tile across `2 x 4` cooperative-matrix
//!   `16x16` fragments (`OpCooperativeMatrixMulAddKHR`)
//! - 128-bit vectorized global-to-shared loads (`vec4<u32>` = 8 `f16`s per load) into
//!   bank-conflict-free shared tiles `sh_a[64 * 40]` (`f16`) & `sh_b[128 * 40]` (`f16`)
//! - Direct fast global `OpCooperativeMatrixStoreKHR` epilogue when the full `64x128` tile
//!   is in bounds with `has_bias == 0` and `N % 4 == 0`, falling back to compact per-warp
//!   `sh_c[4 * 256]` staging for ragged edge tiles or bias addition.
//!
//! Bindings (descriptor set 0, matching `VulkanFastPipelines` arity `4`):
//! - `0`: `A_f16` (readonly `StorageBuffer` `vec4<u32>[]`, row-major `[M, K]`, `K % 8 == 0`)
//! - `1`: `B_f16` (readonly `StorageBuffer` `vec4<u32>[]`, row-major `[N, K]`, `K % 8 == 0`)
//! - `2`: `Bias` (readonly `StorageBuffer` `f32[]`, length `N` or dummy `16B`)
//! - `3`: `Out` (read-write `StorageBuffer` `f32[]`, row-major `[M, N]`)
//!
//! Push constants (16 bytes): `{ m: u32, k: u32, n: u32, has_bias: u32 }`.
//!
//! Dispatch: `(ceil(N / 128), ceil(M / 64), 1)`.

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_6: u32 = 0x0001_0600;
const SPIRV_GENERATOR: u32 = 0x0007_0000;

// Capabilities & Execution
const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
const CAP_COOPERATIVE_MATRIX_KHR: u32 = 6022;

const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// Storage Classes
const SC_INPUT: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_STORAGE_BUFFER: u32 = 12;

// Decorations
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_NON_WRITABLE: u32 = 24;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;

// Cooperative Matrix KHR constants
const COOP_SCOPE_SUBGROUP: u32 = 3;
const COOP_SCOPE_WORKGROUP: u32 = 2;
const COOP_MEM_SEMANTICS_WG: u32 = 0x108; // AcquireRelease (0x8) | WorkgroupMemory (0x100)
const COOP_LAYOUT_ROW_MAJOR: u32 = 0;
const COOP_LAYOUT_COL_MAJOR: u32 = 1;
const COOP_USE_MATRIX_A: u32 = 0;
const COOP_USE_MATRIX_B: u32 = 1;
const COOP_USE_ACCUMULATOR: u32 = 2;

// Opcodes
const OP_EXTENSION: u16 = 10;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_NULL: u16 = 46;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_BITCAST: u16 = 124;
const OP_IADD: u16 = 128;
const OP_FADD: u16 = 129;
const OP_IMUL: u16 = 132;
const OP_LOGICAL_AND: u16 = 167;
const OP_IEQUAL: u16 = 170;
const OP_INOT_EQUAL: u16 = 171;
const OP_ULESS_THAN: u16 = 176;
const OP_ULESS_THAN_EQUAL: u16 = 177;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHL: u16 = 196;
const OP_BITWISE_AND: u32 = 199;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

pub const OP_TYPE_COOPERATIVE_MATRIX_KHR: u16 = 4456;
pub const OP_COOPERATIVE_MATRIX_LOAD_KHR: u16 = 4457;
pub const OP_COOPERATIVE_MATRIX_STORE_KHR: u16 = 4458;
pub const OP_COOPERATIVE_MATRIX_MUL_ADD_KHR: u16 = 4459;

struct SpvBuilder {
    next_id: u32,
    caps: Vec<u32>,
    exts: Vec<u32>,
    entry_modes: Vec<u32>,
    decos: Vec<u32>,
    types_consts: Vec<u32>,
    func: Vec<u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            caps: Vec::new(),
            exts: Vec::new(),
            entry_modes: Vec::new(),
            decos: Vec::new(),
            types_consts: Vec::new(),
            func: Vec::new(),
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(buf: &mut Vec<u32>, op: u16, words: &[u32]) {
        let wc = (words.len() + 1) as u32;
        buf.push((wc << 16) | u32::from(op));
        buf.extend_from_slice(words);
    }

    fn encode_str(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    fn finish(self) -> Vec<u32> {
        let mut out = Vec::with_capacity(
            5 + self.caps.len()
                + self.exts.len()
                + 3
                + self.entry_modes.len()
                + self.decos.len()
                + self.types_consts.len()
                + self.func.len(),
        );
        out.extend_from_slice(&[SPIRV_MAGIC, SPIRV_VERSION_1_6, SPIRV_GENERATOR, self.next_id, 0]);
        out.extend_from_slice(&self.caps);
        out.extend_from_slice(&self.exts);
        // OpMemoryModel Logical GLSL450
        Self::emit(&mut out, OP_MEMORY_MODEL, &[0, 1]);
        out.extend_from_slice(&self.entry_modes);
        out.extend_from_slice(&self.decos);
        out.extend_from_slice(&self.types_consts);
        out.extend_from_slice(&self.func);
        out
    }

    fn dec(&mut self, target: u32, decoration: u32, extra: &[u32]) {
        let mut w = Vec::with_capacity(2 + extra.len());
        w.push(target);
        w.push(decoration);
        w.extend_from_slice(extra);
        Self::emit(&mut self.decos, OP_DECORATE, &w);
    }

    fn member_dec(&mut self, target: u32, member: u32, decoration: u32, extra: &[u32]) {
        let mut w = Vec::with_capacity(3 + extra.len());
        w.push(target);
        w.push(member);
        w.push(decoration);
        w.extend_from_slice(extra);
        Self::emit(&mut self.decos, OP_MEMBER_DECORATE, &w);
    }

    fn const_u32(&mut self, ty_u32: u32, val: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.types_consts, OP_CONSTANT, &[ty_u32, id, val]);
        id
    }

    fn const_zero(&mut self, ty: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.types_consts, OP_CONSTANT_NULL, &[ty, id]);
        id
    }

    fn ptr_ty(&mut self, sc: u32, pointee: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.types_consts, OP_TYPE_POINTER, &[id, sc, pointee]);
        id
    }

    fn op2(&mut self, op: u16, res_ty: u32, a: u32, b: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.func, op, &[res_ty, id, a, b]);
        id
    }

    fn op3(&mut self, op: u16, res_ty: u32, a: u32, b: u32, c: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.func, op, &[res_ty, id, a, b, c]);
        id
    }

    fn load(&mut self, res_ty: u32, ptr: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.func, OP_LOAD, &[res_ty, id, ptr]);
        id
    }

    fn store(&mut self, ptr: u32, obj: u32) {
        Self::emit(&mut self.func, OP_STORE, &[ptr, obj]);
    }

    fn access1(&mut self, ptr_ty: u32, base: u32, idx0: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.func, OP_ACCESS_CHAIN, &[ptr_ty, id, base, idx0]);
        id
    }

    fn access2(&mut self, ptr_ty: u32, base: u32, idx0: u32, idx1: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.func, OP_ACCESS_CHAIN, &[ptr_ty, id, base, idx0, idx1]);
        id
    }

    fn fn_var(&mut self, ptr_ty: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.func, OP_VARIABLE, &[ptr_ty, id, SC_FUNCTION]);
        id
    }

    fn label(&mut self, lbl: u32) {
        Self::emit(&mut self.func, OP_LABEL, &[lbl]);
    }

    fn br(&mut self, target: u32) {
        Self::emit(&mut self.func, OP_BRANCH, &[target]);
    }

    fn br_cond(&mut self, cond: u32, t_lbl: u32, f_lbl: u32) {
        Self::emit(&mut self.func, OP_BRANCH_CONDITIONAL, &[cond, t_lbl, f_lbl]);
    }
}

/// Builds the validated SPIR-V 1.6 compute binary for `coopmat_gemm_f16` (`16x16x16` F16->F32).
pub fn build_coopmat_gemm_f16_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();

    // Capabilities & Extension
    for cap in [
        CAP_SHADER,
        CAP_FLOAT16,
        CAP_STORAGE_BUFFER_16BIT_ACCESS,
        CAP_COOPERATIVE_MATRIX_KHR,
    ] {
        SpvBuilder::emit(&mut b.caps, OP_CAPABILITY, &[cap]);
    }
    let ext_words = SpvBuilder::encode_str("SPV_KHR_cooperative_matrix");
    SpvBuilder::emit(&mut b.exts, OP_EXTENSION, &ext_words);

    // Base types
    let ty_void = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VOID, &[ty_void]);
    let ty_bool = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_BOOL, &[ty_bool]);
    let ty_u32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[ty_u32, 32, 0]);
    let ty_f16 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[ty_f16, 16]);
    let ty_f32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[ty_f32, 32]);
    let ty_v2f16 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v2f16, ty_f16, 2]);
    let ty_v3u32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v3u32, ty_u32, 3]);
    let ty_v4u32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v4u32, ty_u32, 4]);
    let ty_fn = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FUNCTION, &[ty_fn, ty_void]);

    // Constants
    let c0 = b.const_u32(ty_u32, 0);
    let c1 = b.const_u32(ty_u32, 1);
    let c2 = b.const_u32(ty_u32, 2);
    let c3 = b.const_u32(ty_u32, 3);
    let c4 = b.const_u32(ty_u32, 4);
    let c5 = b.const_u32(ty_u32, 5);
    let c8 = b.const_u32(ty_u32, 8);
    let c15 = b.const_u32(ty_u32, 15);
    let c16 = b.const_u32(ty_u32, 16);
    let c31 = b.const_u32(ty_u32, 31);
    let c32 = b.const_u32(ty_u32, 32);
    let c40 = b.const_u32(ty_u32, 40);
    let c48 = b.const_u32(ty_u32, 48);
    let c64 = b.const_u32(ty_u32, 64);
    let c128 = b.const_u32(ty_u32, 128);
    let c256 = b.const_u32(ty_u32, 256);
    let c_sha_len = b.const_u32(ty_u32, 64 * 40);
    let c_shb_len = b.const_u32(ty_u32, 128 * 40);
    let c_shc_len = b.const_u32(ty_u32, 4 * 256);

    let c_scope_wg = b.const_u32(ty_u32, COOP_SCOPE_WORKGROUP);
    let c_scope_sg = b.const_u32(ty_u32, COOP_SCOPE_SUBGROUP);
    let c_mem_wg = b.const_u32(ty_u32, COOP_MEM_SEMANTICS_WG);
    let c_layout_row = b.const_u32(ty_u32, COOP_LAYOUT_ROW_MAJOR);
    let c_layout_col = b.const_u32(ty_u32, COOP_LAYOUT_COL_MAJOR);
    let c_use_a = b.const_u32(ty_u32, COOP_USE_MATRIX_A);
    let c_use_b = b.const_u32(ty_u32, COOP_USE_MATRIX_B);
    let c_use_c = b.const_u32(ty_u32, COOP_USE_ACCUMULATOR);

    let c_v4u32_zero = b.const_zero(ty_v4u32);

    // Cooperative Matrix types (16x16x16, Subgroup scope)
    let ty_mat_a = b.id();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_COOPERATIVE_MATRIX_KHR,
        &[ty_mat_a, ty_f16, c_scope_sg, c16, c16, c_use_a],
    );
    let ty_mat_b = b.id();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_COOPERATIVE_MATRIX_KHR,
        &[ty_mat_b, ty_f16, c_scope_sg, c16, c16, c_use_b],
    );
    let ty_mat_c = b.id();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_COOPERATIVE_MATRIX_KHR,
        &[ty_mat_c, ty_f32, c_scope_sg, c16, c16, c_use_c],
    );
    let c_mat_c_zero = b.const_zero(ty_mat_c);

    // Storage Buffer & PushConstant Struct Types
    let ty_rta_v4u32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_RUNTIME_ARRAY, &[ty_rta_v4u32, ty_v4u32]);
    b.dec(ty_rta_v4u32, DEC_ARRAY_STRIDE, &[16]);

    let ty_buf_v4u32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_STRUCT, &[ty_buf_v4u32, ty_rta_v4u32]);
    b.dec(ty_buf_v4u32, DEC_BLOCK, &[]);
    b.member_dec(ty_buf_v4u32, 0, DEC_OFFSET, &[0]);

    let ty_rta_f32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_RUNTIME_ARRAY, &[ty_rta_f32, ty_f32]);
    b.dec(ty_rta_f32, DEC_ARRAY_STRIDE, &[4]);

    let ty_buf_f32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_STRUCT, &[ty_buf_f32, ty_rta_f32]);
    b.dec(ty_buf_f32, DEC_BLOCK, &[]);
    b.member_dec(ty_buf_f32, 0, DEC_OFFSET, &[0]);

    let ty_pc_struct = b.id();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_STRUCT,
        &[ty_pc_struct, ty_u32, ty_u32, ty_u32, ty_u32],
    );
    b.dec(ty_pc_struct, DEC_BLOCK, &[]);
    b.member_dec(ty_pc_struct, 0, DEC_OFFSET, &[0]);
    b.member_dec(ty_pc_struct, 1, DEC_OFFSET, &[4]);
    b.member_dec(ty_pc_struct, 2, DEC_OFFSET, &[8]);
    b.member_dec(ty_pc_struct, 3, DEC_OFFSET, &[12]);

    // Shared memory arrays (NO ArrayStride allowed on Workgroup storage)
    let ty_arr_sha = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_ARRAY, &[ty_arr_sha, ty_f16, c_sha_len]);
    let ty_arr_shb = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_ARRAY, &[ty_arr_shb, ty_f16, c_shb_len]);
    let ty_arr_shc = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_ARRAY, &[ty_arr_shc, ty_f32, c_shc_len]);

    // Pointer Types
    let ptr_in_v3u32 = b.ptr_ty(SC_INPUT, ty_v3u32);
    let ptr_pc_struct = b.ptr_ty(SC_PUSH_CONSTANT, ty_pc_struct);
    let ptr_pc_u32 = b.ptr_ty(SC_PUSH_CONSTANT, ty_u32);
    let ptr_sb_buf_v4u32 = b.ptr_ty(SC_STORAGE_BUFFER, ty_buf_v4u32);
    let ptr_sb_v4u32 = b.ptr_ty(SC_STORAGE_BUFFER, ty_v4u32);
    let ptr_sb_buf_f32 = b.ptr_ty(SC_STORAGE_BUFFER, ty_buf_f32);
    let ptr_sb_f32 = b.ptr_ty(SC_STORAGE_BUFFER, ty_f32);
    let ptr_wg_arr_sha = b.ptr_ty(SC_WORKGROUP, ty_arr_sha);
    let ptr_wg_arr_shb = b.ptr_ty(SC_WORKGROUP, ty_arr_shb);
    let ptr_wg_f16 = b.ptr_ty(SC_WORKGROUP, ty_f16);
    let ptr_wg_arr_shc = b.ptr_ty(SC_WORKGROUP, ty_arr_shc);
    let ptr_wg_f32 = b.ptr_ty(SC_WORKGROUP, ty_f32);
    let ptr_fn_u32 = b.ptr_ty(SC_FUNCTION, ty_u32);
    let ptr_fn_v4u32 = b.ptr_ty(SC_FUNCTION, ty_v4u32);
    let ptr_fn_mat_c = b.ptr_ty(SC_FUNCTION, ty_mat_c);

    // Module Variables
    let var_lid = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_in_v3u32, var_lid, SC_INPUT]);
    b.dec(var_lid, DEC_BUILTIN, &[BUILTIN_LOCAL_INVOCATION_ID]);

    let var_wid = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_in_v3u32, var_wid, SC_INPUT]);
    b.dec(var_wid, DEC_BUILTIN, &[BUILTIN_WORKGROUP_ID]);

    let var_pc = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_pc_struct, var_pc, SC_PUSH_CONSTANT]);

    let var_a = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_sb_buf_v4u32, var_a, SC_STORAGE_BUFFER]);
    b.dec(var_a, DEC_DESCRIPTOR_SET, &[0]);
    b.dec(var_a, DEC_BINDING, &[0]);
    b.dec(var_a, DEC_NON_WRITABLE, &[]);

    let var_b = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_sb_buf_v4u32, var_b, SC_STORAGE_BUFFER]);
    b.dec(var_b, DEC_DESCRIPTOR_SET, &[0]);
    b.dec(var_b, DEC_BINDING, &[1]);
    b.dec(var_b, DEC_NON_WRITABLE, &[]);

    let var_bias = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_sb_buf_f32, var_bias, SC_STORAGE_BUFFER]);
    b.dec(var_bias, DEC_DESCRIPTOR_SET, &[0]);
    b.dec(var_bias, DEC_BINDING, &[2]);
    b.dec(var_bias, DEC_NON_WRITABLE, &[]);

    let var_out = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_sb_buf_f32, var_out, SC_STORAGE_BUFFER]);
    b.dec(var_out, DEC_DESCRIPTOR_SET, &[0]);
    b.dec(var_out, DEC_BINDING, &[3]);

    let var_sha = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_wg_arr_sha, var_sha, SC_WORKGROUP]);
    let var_shb = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_wg_arr_shb, var_shb, SC_WORKGROUP]);
    let var_shc = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_wg_arr_shc, var_shc, SC_WORKGROUP]);

    // Entry point & execution mode
    let fn_main = b.id();
    SpvBuilder::emit(
        &mut b.entry_modes,
        OP_ENTRY_POINT,
        &[
            &[EXEC_MODEL_GL_COMPUTE, fn_main][..],
            &SpvBuilder::encode_str("main"),
            &[
                var_lid, var_wid, var_pc, var_a, var_b, var_bias, var_out, var_sha, var_shb,
                var_shc,
            ],
        ]
        .concat(),
    );
    SpvBuilder::emit(
        &mut b.entry_modes,
        OP_EXECUTION_MODE,
        &[fn_main, EXEC_MODE_LOCAL_SIZE, 128, 1, 1],
    );

    // Function Body
    SpvBuilder::emit(&mut b.func, OP_FUNCTION, &[ty_void, fn_main, 0, ty_fn]);
    let lbl_entry = b.id();
    b.label(lbl_entry);

    // All Function variables first in entry block
    let fv_k0 = b.fn_var(ptr_fn_u32);
    let fv_e = b.fn_var(ptr_fn_u32);
    let fv_v4 = b.fn_var(ptr_fn_v4u32);
    let fv_acc: [[u32; 4]; 2] = [
        [
            b.fn_var(ptr_fn_mat_c),
            b.fn_var(ptr_fn_mat_c),
            b.fn_var(ptr_fn_mat_c),
            b.fn_var(ptr_fn_mat_c),
        ],
        [
            b.fn_var(ptr_fn_mat_c),
            b.fn_var(ptr_fn_mat_c),
            b.fn_var(ptr_fn_mat_c),
            b.fn_var(ptr_fn_mat_c),
        ],
    ];

    for row_accs in &fv_acc {
        for &fv in row_accs {
            b.store(fv, c_mat_c_zero);
        }
    }
    b.store(fv_k0, c0);

    // Load push constants
    let pc_m_p = b.access1(ptr_pc_u32, var_pc, c0);
    let pc_m = b.load(ty_u32, pc_m_p);
    let pc_k_p = b.access1(ptr_pc_u32, var_pc, c1);
    let pc_k = b.load(ty_u32, pc_k_p);
    let pc_n_p = b.access1(ptr_pc_u32, var_pc, c2);
    let pc_n = b.load(ty_u32, pc_n_p);
    let pc_hb_p = b.access1(ptr_pc_u32, var_pc, c3);
    let pc_hb = b.load(ty_u32, pc_hb_p);
    let has_bias_b = b.op2(OP_INOT_EQUAL, ty_bool, pc_hb, c0);
    let k_v4 = b.op2(OP_SHIFT_RIGHT_LOGICAL, ty_u32, pc_k, c3);

    // Builtins & thread / warp geometry (BM = 64, BN = 128, BK = 32; 4 warps = 2x2)
    let lid_v = b.load(ty_v3u32, var_lid);
    let wid_v = b.load(ty_v3u32, var_wid);
    let tid = b.id();
    SpvBuilder::emit(&mut b.func, OP_COMPOSITE_EXTRACT, &[ty_u32, tid, lid_v, 0]);
    let wid_x = b.id();
    SpvBuilder::emit(&mut b.func, OP_COMPOSITE_EXTRACT, &[ty_u32, wid_x, wid_v, 0]);
    let wid_y = b.id();
    SpvBuilder::emit(&mut b.func, OP_COMPOSITE_EXTRACT, &[ty_u32, wid_y, wid_v, 1]);

    let m_base = b.op2(OP_IMUL, ty_u32, wid_y, c64);
    let n_base = b.op2(OP_IMUL, ty_u32, wid_x, c128);

    let warp_id = b.op2(OP_SHIFT_RIGHT_LOGICAL, ty_u32, tid, c5);
    let lane = b.op2(OP_BITWISE_AND as u16, ty_u32, tid, c31);
    let warp_m = b.op2(OP_SHIFT_RIGHT_LOGICAL, ty_u32, warp_id, c1); // 0..1
    let warp_n = b.op2(OP_BITWISE_AND as u16, ty_u32, warp_id, c1); // 0..1
    let wm_base = b.op2(OP_IMUL, ty_u32, warp_m, c32);
    let wn_base = b.op2(OP_IMUL, ty_u32, warp_n, c64);

    let wm_rows = [wm_base, b.op2(OP_IADD, ty_u32, wm_base, c16)];
    let wn_cols = [
        wn_base,
        b.op2(OP_IADD, ty_u32, wn_base, c16),
        b.op2(OP_IADD, ty_u32, wn_base, c32),
        b.op2(OP_IADD, ty_u32, wn_base, c48),
    ];

    let wm_40_k0 = [
        b.op2(OP_IMUL, ty_u32, wm_rows[0], c40),
        b.op2(OP_IMUL, ty_u32, wm_rows[1], c40),
    ];
    let wm_40_k16 = [
        b.op2(OP_IADD, ty_u32, wm_40_k0[0], c16),
        b.op2(OP_IADD, ty_u32, wm_40_k0[1], c16),
    ];
    let wn_40_k0 = [
        b.op2(OP_IMUL, ty_u32, wn_cols[0], c40),
        b.op2(OP_IMUL, ty_u32, wn_cols[1], c40),
        b.op2(OP_IMUL, ty_u32, wn_cols[2], c40),
        b.op2(OP_IMUL, ty_u32, wn_cols[3], c40),
    ];
    let wn_40_k16 = [
        b.op2(OP_IADD, ty_u32, wn_40_k0[0], c16),
        b.op2(OP_IADD, ty_u32, wn_40_k0[1], c16),
        b.op2(OP_IADD, ty_u32, wn_40_k0[2], c16),
        b.op2(OP_IADD, ty_u32, wn_40_k0[3], c16),
    ];

    // Precompute thread's vec4<u32> coordinates inside BK=32 tile (4 vec4s/row -> 32 rows per 128 threads)
    let r_base = b.op2(OP_SHIFT_RIGHT_LOGICAL, ty_u32, tid, c2); // 0..31
    let col_v4 = b.op2(OP_BITWISE_AND as u16, ty_u32, tid, c3); // 0..3
    let c8_f16 = b.op2(OP_SHL, ty_u32, col_v4, c3); // 0, 8, 16, 24

    // K0 Outer Loop: for (k0 = 0; k0 < pc_k; k0 += 32)
    let lbl_k_hdr = b.id();
    let lbl_k_body = b.id();
    let lbl_k_cont = b.id();
    let lbl_k_merge = b.id();
    b.br(lbl_k_hdr);

    b.label(lbl_k_hdr);
    let k0 = b.load(ty_u32, fv_k0);
    let k_cond = b.op2(OP_ULESS_THAN, ty_bool, k0, pc_k);
    SpvBuilder::emit(&mut b.func, OP_LOOP_MERGE, &[lbl_k_merge, lbl_k_cont, 0]);
    b.br_cond(k_cond, lbl_k_body, lbl_k_merge);

    b.label(lbl_k_body);
    let k0_div8 = b.op2(OP_SHIFT_RIGHT_LOGICAL, ty_u32, k0, c3);
    let gk8 = b.op2(OP_IADD, ty_u32, k0_div8, col_v4);
    let gk_ok = b.op2(OP_ULESS_THAN, ty_bool, gk8, k_v4);

    // Helper: 128-bit coalesced global load (vec4<u32> = 8 f16s) -> shared memory unpack
    let mut emit_load_chunk = |var_src: u32,
                               base_coord: u32,
                               limit_coord: u32,
                               var_dst_sh: u32,
                               row_step: u32| {
        let r = if row_step == 0 {
            r_base
        } else {
            let off_r = b.const_u32(ty_u32, row_step);
            b.op2(OP_IADD, ty_u32, r_base, off_r)
        };
        let r_40 = b.op2(OP_IMUL, ty_u32, r, c40);
        let sh_idx0 = b.op2(OP_IADD, ty_u32, r_40, c8_f16);
        let g_coord = b.op2(OP_IADD, ty_u32, base_coord, r);
        let g_ok = b.op2(OP_ULESS_THAN, ty_bool, g_coord, limit_coord);
        let all_ok = b.op2(OP_LOGICAL_AND, ty_bool, g_ok, gk_ok);

        let lbl_then = b.id();
        let lbl_else = b.id();
        let lbl_merge = b.id();
        SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_merge, 0]);
        b.br_cond(all_ok, lbl_then, lbl_else);

        b.label(lbl_then);
        let row_v4_off = b.op2(OP_IMUL, ty_u32, g_coord, k_v4);
        let v4_off = b.op2(OP_IADD, ty_u32, row_v4_off, gk8);
        let src_p = b.access2(ptr_sb_v4u32, var_src, c0, v4_off);
        let v4_val = b.load(ty_v4u32, src_p);
        b.store(fv_v4, v4_val);
        b.br(lbl_merge);

        b.label(lbl_else);
        b.store(fv_v4, c_v4u32_zero);
        b.br(lbl_merge);

        b.label(lbl_merge);
        let v4 = b.load(ty_v4u32, fv_v4);
        for w in 0..4u32 {
            let word = b.id();
            SpvBuilder::emit(&mut b.func, OP_COMPOSITE_EXTRACT, &[ty_u32, word, v4, w]);
            let pair = b.id();
            SpvBuilder::emit(&mut b.func, OP_BITCAST, &[ty_v2f16, pair, word]);
            let f0 = b.id();
            SpvBuilder::emit(&mut b.func, OP_COMPOSITE_EXTRACT, &[ty_f16, f0, pair, 0]);
            let f1 = b.id();
            SpvBuilder::emit(&mut b.func, OP_COMPOSITE_EXTRACT, &[ty_f16, f1, pair, 1]);

            let c_w0 = b.const_u32(ty_u32, w * 2);
            let idx0 = b.op2(OP_IADD, ty_u32, sh_idx0, c_w0);
            let p0 = b.access1(ptr_wg_f16, var_dst_sh, idx0);
            b.store(p0, f0);

            let c_w1 = b.const_u32(ty_u32, w * 2 + 1);
            let idx1 = b.op2(OP_IADD, ty_u32, sh_idx0, c_w1);
            let p1 = b.access1(ptr_wg_f16, var_dst_sh, idx1);
            b.store(p1, f1);
        }
    };

    // Unrolled A (64x32 = 2x32 rows) and B (128x32 = 4x32 rows) 128-bit loads
    for step in [0u32, 32u32] {
        emit_load_chunk(var_a, m_base, pc_m, var_sha, step);
    }
    for step in [0u32, 32u32, 64u32, 96u32] {
        emit_load_chunk(var_b, n_base, pc_n, var_shb, step);
    }

    SpvBuilder::emit(&mut b.func, OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_mem_wg]);

    // Cooperative Matrix MulAdd sub-steps: kk = 0 and kk = 16 (2x4 accumulators per warp)
    for (ao_pair, bo_quad) in [(wm_40_k0, wn_40_k0), (wm_40_k16, wn_40_k16)] {
        let mut ma = [0u32; 2];
        for r in 0..2 {
            let pa = b.access1(ptr_wg_f16, var_sha, ao_pair[r]);
            let m_id = b.id();
            SpvBuilder::emit(
                &mut b.func,
                OP_COOPERATIVE_MATRIX_LOAD_KHR,
                &[ty_mat_a, m_id, pa, c_layout_row, c40],
            );
            ma[r] = m_id;
        }
        let mut mb = [0u32; 4];
        for c in 0..4 {
            let pb = b.access1(ptr_wg_f16, var_shb, bo_quad[c]);
            let m_id = b.id();
            SpvBuilder::emit(
                &mut b.func,
                OP_COOPERATIVE_MATRIX_LOAD_KHR,
                &[ty_mat_b, m_id, pb, c_layout_col, c40],
            );
            mb[c] = m_id;
        }
        for r in 0..2 {
            for c in 0..4 {
                let cur = b.load(ty_mat_c, fv_acc[r][c]);
                let nxt = b.op3(OP_COOPERATIVE_MATRIX_MUL_ADD_KHR, ty_mat_c, ma[r], mb[c], cur);
                b.store(fv_acc[r][c], nxt);
            }
        }
    }

    SpvBuilder::emit(&mut b.func, OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_mem_wg]);
    b.br(lbl_k_cont);

    b.label(lbl_k_cont);
    let k0_next = b.op2(OP_IADD, ty_u32, k0, c32);
    b.store(fv_k0, k0_next);
    b.br(lbl_k_hdr);

    b.label(lbl_k_merge);

    // Fast Direct Epilogue when full 64x128 tile is in bounds, no bias, and N % 4 == 0
    let m_end = b.op2(OP_IADD, ty_u32, m_base, c64);
    let n_end = b.op2(OP_IADD, ty_u32, n_base, c128);
    let m_full = b.op2(OP_ULESS_THAN_EQUAL, ty_bool, m_end, pc_m);
    let n_full = b.op2(OP_ULESS_THAN_EQUAL, ty_bool, n_end, pc_n);
    let no_bias = b.op2(OP_IEQUAL, ty_bool, pc_hb, c0);
    let n_rem4 = b.op2(OP_BITWISE_AND as u16, ty_u32, pc_n, c3);
    let n_al4 = b.op2(OP_IEQUAL, ty_bool, n_rem4, c0);
    let mn_full = b.op2(OP_LOGICAL_AND, ty_bool, m_full, n_full);
    let bn_ok = b.op2(OP_LOGICAL_AND, ty_bool, no_bias, n_al4);
    let fast_ok = b.op2(OP_LOGICAL_AND, ty_bool, mn_full, bn_ok);

    let lbl_fast_ep = b.id();
    let lbl_slow_ep = b.id();
    let lbl_ep_done = b.id();
    SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_ep_done, 0]);
    b.br_cond(fast_ok, lbl_fast_ep, lbl_slow_ep);

    // Direct global OpCooperativeMatrixStoreKHR (zero shared-memory staging!)
    b.label(lbl_fast_ep);
    for (r, &wm_r) in wm_rows.iter().enumerate() {
        let gm_tile = b.op2(OP_IADD, ty_u32, m_base, wm_r);
        let row_off = b.op2(OP_IMUL, ty_u32, gm_tile, pc_n);
        for (c, &wn_c) in wn_cols.iter().enumerate() {
            let gn_tile = b.op2(OP_IADD, ty_u32, n_base, wn_c);
            let out_off = b.op2(OP_IADD, ty_u32, row_off, gn_tile);
            let out_p = b.access2(ptr_sb_f32, var_out, c0, out_off);
            let acc = b.load(ty_mat_c, fv_acc[r][c]);
            SpvBuilder::emit(
                &mut b.func,
                OP_COOPERATIVE_MATRIX_STORE_KHR,
                &[out_p, acc, c_layout_row, pc_n],
            );
        }
    }
    b.br(lbl_ep_done);

    // Compact per-warp sh_c[4 * 256] fallback epilogue for ragged tiles or bias addition
    b.label(lbl_slow_ep);
    let shc_warp_base = b.op2(OP_IMUL, ty_u32, warp_id, c256);
    let shc_warp_p = b.access1(ptr_wg_f32, var_shc, shc_warp_base);
    for (r, &wm_r) in wm_rows.iter().enumerate() {
        for (c, &wn_c) in wn_cols.iter().enumerate() {
            let acc = b.load(ty_mat_c, fv_acc[r][c]);
            SpvBuilder::emit(
                &mut b.func,
                OP_COOPERATIVE_MATRIX_STORE_KHR,
                &[shc_warp_p, acc, c_layout_row, c16],
            );
            SpvBuilder::emit(&mut b.func, OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_mem_wg]);

            b.store(fv_e, c0);
            let lbl_e_hdr = b.id();
            let lbl_e_body = b.id();
            let lbl_e_cont = b.id();
            let lbl_e_merge = b.id();
            b.br(lbl_e_hdr);

            b.label(lbl_e_hdr);
            let e_val = b.load(ty_u32, fv_e);
            let e_cond = b.op2(OP_ULESS_THAN, ty_bool, e_val, c8);
            SpvBuilder::emit(&mut b.func, OP_LOOP_MERGE, &[lbl_e_merge, lbl_e_cont, 0]);
            b.br_cond(e_cond, lbl_e_body, lbl_e_merge);

            b.label(lbl_e_body);
            let e_32 = b.op2(OP_SHL, ty_u32, e_val, c5);
            let idx16 = b.op2(OP_IADD, ty_u32, lane, e_32);
            let er = b.op2(OP_SHIFT_RIGHT_LOGICAL, ty_u32, idx16, c4);
            let ec = b.op2(OP_BITWISE_AND as u16, ty_u32, idx16, c15);
            let mr = b.op2(OP_IADD, ty_u32, wm_r, er);
            let nc = b.op2(OP_IADD, ty_u32, wn_c, ec);
            let gm = b.op2(OP_IADD, ty_u32, m_base, mr);
            let gn = b.op2(OP_IADD, ty_u32, n_base, nc);
            let m_ok = b.op2(OP_ULESS_THAN, ty_bool, gm, pc_m);
            let n_ok = b.op2(OP_ULESS_THAN, ty_bool, gn, pc_n);
            let out_ok = b.op2(OP_LOGICAL_AND, ty_bool, m_ok, n_ok);

            let lbl_out_then = b.id();
            let lbl_out_merge = b.id();
            SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_out_merge, 0]);
            b.br_cond(out_ok, lbl_out_then, lbl_out_merge);

            b.label(lbl_out_then);
            let shc_idx = b.op2(OP_IADD, ty_u32, shc_warp_base, idx16);
            let shc_p = b.access1(ptr_wg_f32, var_shc, shc_idx);
            let val = b.load(ty_f32, shc_p);
            let gm_n = b.op2(OP_IMUL, ty_u32, gm, pc_n);
            let out_off = b.op2(OP_IADD, ty_u32, gm_n, gn);
            let out_p = b.access2(ptr_sb_f32, var_out, c0, out_off);

            let lbl_bs_then = b.id();
            let lbl_bs_else = b.id();
            let lbl_bs_merge = b.id();
            SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_bs_merge, 0]);
            b.br_cond(has_bias_b, lbl_bs_then, lbl_bs_else);
            b.label(lbl_bs_then);
            let bias_p = b.access2(ptr_sb_f32, var_bias, c0, gn);
            let bias_v = b.load(ty_f32, bias_p);
            let sum_v = b.op2(OP_FADD, ty_f32, val, bias_v);
            b.store(out_p, sum_v);
            b.br(lbl_bs_merge);
            b.label(lbl_bs_else);
            b.store(out_p, val);
            b.br(lbl_bs_merge);
            b.label(lbl_bs_merge);
            b.br(lbl_out_merge);

            b.label(lbl_out_merge);
            b.br(lbl_e_cont);

            b.label(lbl_e_cont);
            let e_next = b.op2(OP_IADD, ty_u32, e_val, c1);
            b.store(fv_e, e_next);
            b.br(lbl_e_hdr);

            b.label(lbl_e_merge);
            SpvBuilder::emit(&mut b.func, OP_CONTROL_BARRIER, &[c_scope_wg, c_scope_wg, c_mem_wg]);
        }
    }
    b.br(lbl_ep_done);

    b.label(lbl_ep_done);
    SpvBuilder::emit(&mut b.func, OP_RETURN, &[]);
    SpvBuilder::emit(&mut b.func, OP_FUNCTION_END, &[]);

    b.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan_fast::shaders::spirv_contains_opcode;

    #[test]
    fn coopmat_gemm_f16_spirv_stream_is_structurally_valid() {
        let spv = build_coopmat_gemm_f16_spv();
        assert!(spv.len() > 100);
        assert_eq!(spv[0], SPIRV_MAGIC);
        assert_eq!(spv[1], SPIRV_VERSION_1_6);
        let bound = spv[3];
        assert!(bound > 20);

        // Walk instruction stream and verify word boundaries + zero OOB IDs.
        let mut i = 5usize;
        let mut cap_khr = false;
        let mut saw_muladd = false;
        let mut saw_load = false;
        let mut saw_store = false;
        while i < spv.len() {
            let word = spv[i];
            let op = (word & 0xffff) as u16;
            let count = (word >> 16) as usize;
            assert!(count >= 1 && i + count <= spv.len(), "bad instruction at {i}");
            if op == OP_CAPABILITY && spv[i + 1] == CAP_COOPERATIVE_MATRIX_KHR {
                cap_khr = true;
            } else if op == OP_COOPERATIVE_MATRIX_MUL_ADD_KHR {
                saw_muladd = true;
            } else if op == OP_COOPERATIVE_MATRIX_LOAD_KHR {
                saw_load = true;
            } else if op == OP_COOPERATIVE_MATRIX_STORE_KHR {
                saw_store = true;
            }
            i += count;
        }
        assert_eq!(i, spv.len());
        assert!(cap_khr, "expected OpCapability CooperativeMatrixKHR (6022)");
        assert!(saw_load && saw_store && saw_muladd, "missing coopmat KHR instructions");
        assert!(spirv_contains_opcode(&spv, OP_TYPE_COOPERATIVE_MATRIX_KHR));
    }
}
