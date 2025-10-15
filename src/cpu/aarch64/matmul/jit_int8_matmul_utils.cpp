/*******************************************************************************
* Copyright 2025 FUJITSU LIMITED
* Copyright 2025 Arm Ltd. and affiliates
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/

#include <cassert>

#include "common/math_utils.hpp"
#include "cpu/aarch64/jit_generator.hpp"
#include "cpu/aarch64/matmul/jit_int8_matmul_utils.hpp"

#define GET_OFF(field) (uint32_t) offsetof(dyn_params_t, field)

#define LDR_IMM(reg, addr, off) \
    { \
        const uint64_t IMM12_MASK = ~uint64_t(0xfff); \
        if (((off)&IMM12_MASK) == 0) { \
            ldr(reg, ptr(addr, off)); \
        } else { \
            add_imm(X_DEFAULT_ADDR, addr, off, X_TMP_0); \
            ldr(reg, ptr(X_DEFAULT_ADDR)); \
        } \
    }

#define VCHECK_BG(f, msg, ...) \
    VCHECK(primitive, create, dispatch, brgemm_matmul, f, msg, ##__VA_ARGS__);

namespace dnnl {
namespace impl {
namespace cpu {
namespace aarch64 {
namespace matmul {

using namespace Xbyak_aarch64;
using namespace dnnl::impl::format_tag;
using namespace dnnl::impl::utils;

using namespace nstl;

using namespace data_type;

/**
 * @brief Reorders a block of matrix A (source).
 *
 * This function packs a small block of the source matrix A of size `lp x kt`
 * (where `lp <= m_blk` and `kt <= k_blk`). The source data is read row by row
 * from a plain layout and written into the destination buffer in a format
 that is contiguous for the microkernel. If `lp < m_blk`, the remaining rows
 * in the destination block are zero-padded.
 *
 * @param lp The number of rows to process (height of the block).
 * @param kt The number of columns to process (width of the block). A value > 0
 * indicates a tail case where predicate registers should be used for loads.
 */
void jit_int8_matmul_utils_kernel_t::reo_A_8x8(int lp, int kt) {
    mov(reg_tmp_1, reg_tmp);
    if (kt > 0) {
        // K-dimension tail case: Use predicated loads to handle widths < 8.
        for (int i = 0; i < lp; i++) {
            ld1b(ZRegB(i), prd_ld, ptr(reg_tmp_1));
            add_imm(reg_tmp_1, reg_tmp_1, dyn_.K, X_TMP_0);
            st1b(ZRegB(i), prd_st, ptr(reg_dst));
            add_imm(reg_dst, reg_dst, dyn_.k_blk, X_TMP_0);
        }
        // Zero-pad any remaining rows in the M-dimension block.
        for (int i = 0; i < dyn_.m_blk - lp; i++) {
            mov(ZRegB(i), 0);
            st1b(ZRegB(i), prd_st, ptr(reg_dst));
            add_imm(reg_dst, reg_dst, dyn_.k_blk, X_TMP_0);
        }
    } else {
        // Main case (no K-tail): Load full 8-byte chunks.
        for (int i = 0; i < lp; i++) {
            ldr(DReg(i), ptr(reg_tmp_1));
            add_imm(reg_tmp_1, reg_tmp_1, dyn_.K, X_TMP_0);
            str(DReg(i), ptr(reg_dst));
            add_imm(reg_dst, reg_dst, dyn_.k_blk, X_TMP_0);
        }
        // Zero-pad any remaining rows in the M-dimension block.
        for (int i = 0; i < dyn_.m_blk - lp; i++) {
            mov(ZRegB(i), 0);
            st1b(ZRegB(i), prd_st, ptr(reg_dst));
            add_imm(reg_dst, reg_dst, dyn_.k_blk, X_TMP_0);
        }
    }
}

/**
 * @brief Reorders a block of matrix B (weights).
 *
 * This function packs a block of the weights matrix B. It reads `lp` rows
 * (from the K dimension) and `dyn_.n_blk` columns. The data is then
 * interleaved using `zip` instructions. This specific interleaving pattern
 * arranges the data so that the main matmul kernel can access it with contiguous
 * vector loads, which is crucial for performance.
 *
 * The `8xN` in the name refers to the `k_blk` of 8 and the variable `n_blk`.
 *
 * @param lp The number of rows to process (from K dim, `lp <= k_blk`).
 * @param nt The tail size for the N dimension. If `nt > 0`, predicated loads
 * are used.
 */
void jit_int8_matmul_utils_kernel_t::reo_B_8xN(int lp, int nt) {
    auto p = (nt > 0) ? prd_p3 : prd_ld;
    mov(reg_tmp, reg_aux_a);
    for (int i = 0; i < lp; i++) {
        ld1b(ZRegB(i), p, ptr(reg_tmp));
        add_imm(reg_tmp, reg_tmp, dyn_.N, X_TMP_4);
    }
    // Zero-pad if we are in the K-tail case.
    for (int i = lp; i < dyn_.k_blk; i++) {
        mov(ZRegB(i), 0);
    }

    // Interleave bytes, then half-words, then single-precision words.
    // This transforms the data into the packed format required by the microkernel.
    // The goal is to arrange elements that will be multiplied together contiguously
    // in memory.
    //
    // For SVE-256 (32 bytes), this sequence of `zip` instructions performs a
    // block transpose on the `k_blk x n_blk` (e.g., 8x16 or 8x24) tile of
    // matrix B. The `smmla` instruction in the microkernel expects data to be
    // structured in a way that allows it to perform its matrix multiplication
    // on small internal tiles. This packing ensures that when the microkernel
    // performs a contiguous vector load (`ld1b`), it gets a `k_blk`-element
    // segment of a column of B, which is exactly what's needed for the
    // multiply-accumulate operation against the broadcasted values from matrix A.
    //
    // For SVE-128 (16 bytes), the packing is simpler as each vector holds
    // only n_blk=2 columns instead of n_blk=4.
    
    if (dyn_.sve_len == 16) {
        // SVE-128: Pack 8 rows × 2 columns into 16 bytes per vector
        // Need to produce output in same multi-vector format as SVE-256 for ld_block > 1
        
        // Step 1: Interleave bytes from pairs of rows
        zip1(ZRegB(0), ZRegB(0), ZRegB(1));
        zip2(ZRegB(8), ZRegB(0), ZRegB(1));
        zip1(ZRegB(2), ZRegB(2), ZRegB(3));
        zip2(ZRegB(10), ZRegB(2), ZRegB(3));
        zip1(ZRegB(4), ZRegB(4), ZRegB(5));
        zip2(ZRegB(12), ZRegB(4), ZRegB(5));
        zip1(ZRegB(6), ZRegB(6), ZRegB(7));
        zip2(ZRegB(14), ZRegB(6), ZRegB(7));
        
        // Step 2: Interleave halfwords to group 4 rows
        zip1(ZRegH(0), ZRegH(0), ZRegH(2));
        zip2(ZRegH(1), ZRegH(8), ZRegH(10));
        zip1(ZRegH(4), ZRegH(4), ZRegH(6));
        zip2(ZRegH(5), ZRegH(12), ZRegH(14));
        
        // Step 3: Final interleave words to get all 8 rows
        zip1(ZRegS(0), ZRegS(0), ZRegS(4));
        zip2(ZRegS(2), ZRegS(1), ZRegS(5));
        
        // Store vectors - need to store enough for the microkernel to load
        // For n_blk=2, each ld_block covers 2 columns, stored as separate vectors
        str(ZReg(0), ptr(reg_aux_b, 0, MUL_VL));
        str(ZReg(2), ptr(reg_aux_b, 1, MUL_VL));
        if (dyn_.n_blk > 4) {
            // For larger blocks (though n_blk=2 is standard for SVE-128)
            str(ZReg(1), ptr(reg_aux_b, 2, MUL_VL));
            str(ZReg(6), ptr(reg_aux_b, 3, MUL_VL));
        }
        if (dyn_.n_blk > 8) {
            str(ZReg(8), ptr(reg_aux_b, 4, MUL_VL));
            str(ZReg(10), ptr(reg_aux_b, 5, MUL_VL));
        }
    } else {
        // SVE-256: Pack 8 rows × 4 columns (original logic)
        zip2(ZRegB(8), ZRegB(0), ZRegB(1));
        zip1(ZRegB(0), ZRegB(0), ZRegB(1));
        zip2(ZRegB(10), ZRegB(2), ZRegB(3));
        zip1(ZRegB(2), ZRegB(2), ZRegB(3));
        zip2(ZRegB(12), ZRegB(4), ZRegB(5));
        zip1(ZRegB(4), ZRegB(4), ZRegB(5));
        zip2(ZRegB(14), ZRegB(6), ZRegB(7));
        zip1(ZRegB(6), ZRegB(6), ZRegB(7));

        zip2(ZRegH(1), ZRegH(0), ZRegH(2));
        zip1(ZRegH(0), ZRegH(0), ZRegH(2));
        zip2(ZRegH(5), ZRegH(4), ZRegH(6));
        zip1(ZRegH(4), ZRegH(4), ZRegH(6));
        zip1(ZRegH(8), ZRegH(8), ZRegH(10));
        zip1(ZRegH(12), ZRegH(12), ZRegH(14));

        zip2(ZRegS(2), ZRegS(0), ZRegS(4));
        zip1(ZRegS(0), ZRegS(0), ZRegS(4));
        zip2(ZRegS(6), ZRegS(1), ZRegS(5));
        zip1(ZRegS(1), ZRegS(1), ZRegS(5));
        zip2(ZRegS(10), ZRegS(8), ZRegS(12));
        zip1(ZRegS(8), ZRegS(8), ZRegS(12));

        str(ZReg(0), ptr(reg_aux_b, 0, MUL_VL));
        str(ZReg(2), ptr(reg_aux_b, 1, MUL_VL));
        if (dyn_.n_blk > 8) {
            str(ZReg(1), ptr(reg_aux_b, 2, MUL_VL));
            str(ZReg(6), ptr(reg_aux_b, 3, MUL_VL));
        }
        if (dyn_.n_blk > 16) {
            str(ZReg(8), ptr(reg_aux_b, 4, MUL_VL));
            str(ZReg(10), ptr(reg_aux_b, 5, MUL_VL));
        }
    }

    add_imm(reg_aux_b, reg_aux_b, dyn_.n_blk * dyn_.k_blk, X_TMP_4);
}

void jit_int8_matmul_utils_kernel_t::gen_reo_a() {

    // `ktl` is the tail size for the K dimension. If there's no tail,
    // it's the full block size.
    int ktl = (dyn_.ktail) ? dyn_.ktail : dyn_.k_blk;

    set_preg(prd_ld.b, ktl, X_TMP_0, X_TMP_1);
    set_preg(prd_st.b, dyn_.k_blk, X_TMP_0, X_TMP_1);

    // `lp` is the number of rows to process in the M dimension for the tail case.
    int lp = (dyn_.mtail) ? dyn_.mtail : dyn_.m_blk;

    Label m_loop, last_m, m_end, k_loop, last_k, k_end, k_loop_1, last_k_1,
            k_end_1;

    LDR_IMM(reg_max, reg_param, GET_OFF(nk));
    LDR_IMM(reg_min, reg_param, GET_OFF(nm));

    LDR_IMM(reg_tmp_2, reg_param, GET_OFF(tl));
    ldr(WReg(reg_tail.getIdx()), ptr(reg_tmp_2));

    LDR_IMM(reg_tmp_2, reg_param, GET_OFF(mtl));
    ldr(WReg(reg_m_tail.getIdx()), ptr(reg_tmp_2));

    ldr(WReg(reg_m_loop.getIdx()), ptr(reg_min));

    cmp(reg_m_loop, 1);
    b(EQ, last_m); // If only one M-block, jump to tail handling.
    L(m_loop);
    ldr(WReg(reg_k_loop.getIdx()), ptr(reg_max));
    mov(reg_tmp, reg_src);
    cmp(reg_k_loop, 1);
    b(EQ, last_k); // If only one K-block, jump to tail handling.
    L(k_loop);
    // Main loop body: process a full `m_blk x k_blk` block.
    reo_A_8x8(dyn_.m_blk, 0);
    add_imm(reg_tmp, reg_tmp, dyn_.k_blk, X_TMP_0);
    sub(reg_k_loop, reg_k_loop, 1);
    cmp(reg_k_loop, 1);
    b(GT, k_loop);
    b(LT, k_end);
    L(last_k);
    sub(reg_k_loop, reg_k_loop, 1);
    cmp(reg_tail, 0);
    b(EQ, k_loop);
    // K-tail handling for the main M-loop.
    reo_A_8x8(dyn_.m_blk, 1);
    L(k_end);
    add_imm(reg_src, reg_src, dyn_.K * dyn_.m_blk, X_TMP_0);
    sub(reg_m_loop, reg_m_loop, 1);
    cmp(reg_m_loop, 1);
    b(GT, m_loop);
    b(LT, m_end);

    L(last_m);
    sub(reg_m_loop, reg_m_loop, 1);
    cmp(reg_m_tail, 0);
    b(EQ, m_loop);
    ldr(WReg(reg_k_loop.getIdx()), ptr(reg_max));
    mov(reg_tmp, reg_src);
    cmp(reg_k_loop, 1);
    b(EQ, last_k_1);
    L(k_loop_1);
    // Loop body for the final M-tail block.
    reo_A_8x8(lp, 0);
    add_imm(reg_tmp, reg_tmp, dyn_.k_blk, X_TMP_0);
    sub(reg_k_loop, reg_k_loop, 1);
    cmp(reg_k_loop, 1);
    b(GT, k_loop_1);
    b(LT, k_end_1);
    L(last_k_1);
    sub(reg_k_loop, reg_k_loop, 1);
    cmp(reg_tail, 0);
    b(EQ, k_loop_1);
    // K-tail handling for the final M-tail block.
    reo_A_8x8(lp, 1);
    L(k_end_1);
    L(m_end);
}

void jit_int8_matmul_utils_kernel_t::gen_reo_b() {

    // `lp` is the tail size for the K dimension.
    int lp = (dyn_.ktail > 0) ? dyn_.ktail : dyn_.k_blk;

    set_preg(prd_ld.b, dyn_.n_blk, X_TMP_4, X_TMP_1);
    set_preg(prd_p3.b, dyn_.ntail, X_TMP_4, X_TMP_1);

    LDR_IMM(reg_max, reg_param, GET_OFF(nn));
    LDR_IMM(reg_min, reg_param, GET_OFF(nk));

    LDR_IMM(reg_tmp_2, reg_param, GET_OFF(tl));
    ldr(WReg(reg_tail.getIdx()), ptr(reg_tmp_2));

    LDR_IMM(reg_tmp_2, reg_param, GET_OFF(ntl));
    ldr(WReg(reg_n_tail.getIdx()), ptr(reg_tmp_2));

    ldr(WReg(reg_n_loop.getIdx()), ptr(reg_max));
    ldr(WReg(reg_k_loop.getIdx()), ptr(reg_min));

    mov(reg_aux_a, reg_src);
    mov(reg_aux_b, reg_dst);

    Label n_loop, last_n, n_end, k_loop, last_k, k_end, k_loop_1, last_k_1,
            k_end_1;

    cmp(reg_n_loop, 1);
    b(EQ, last_n);
    L(n_loop);
    ldr(WReg(reg_k_loop.getIdx()), ptr(reg_min));
    mov(reg_aux_a, reg_src);
    cmp(reg_k_loop, 1);
    b(EQ, last_k);
    L(k_loop);
    // Process a full `k_blk x n_blk` block.
    reo_B_8xN(dyn_.k_blk, 0);
    add_imm(reg_aux_a, reg_aux_a, dyn_.k_blk * dyn_.N, X_TMP_4);
    sub(reg_k_loop, reg_k_loop, 1);
    cmp(reg_k_loop, 1);
    b(GT, k_loop);
    b(LT, k_end);
    L(last_k);
    sub(reg_k_loop, reg_k_loop, 1);
    cmp(reg_tail, 0);
    b(EQ, k_loop);
    // Handle K-tail for the main N-loop.
    reo_B_8xN(lp, 0);
    L(k_end);
    add_imm(reg_src, reg_src, dyn_.n_blk, X_TMP_4);
    sub(reg_n_loop, reg_n_loop, 1);
    cmp(reg_n_loop, 1);
    b(GT, n_loop);
    b(LT, n_end);

    L(last_n);
    sub(reg_n_loop, reg_n_loop, 1);
    cmp(reg_n_tail, 0);
    b(EQ, n_loop);
    ldr(WReg(reg_k_loop.getIdx()), ptr(reg_min));
    mov(reg_aux_a, reg_src);
    cmp(reg_k_loop, 1);
    b(EQ, last_k_1);
    L(k_loop_1);
    // Handle N-tail block processing.
    reo_B_8xN(dyn_.k_blk, dyn_.ntail);
    add_imm(reg_aux_a, reg_aux_a, dyn_.k_blk * dyn_.N, X_TMP_4);
    sub(reg_k_loop, reg_k_loop, 1);
    cmp(reg_k_loop, 1);
    b(GT, k_loop_1);
    b(LT, k_end_1);
    L(last_k_1);
    sub(reg_k_loop, reg_k_loop, 1);
    cmp(reg_tail, 0);
    b(EQ, k_loop_1);
    // Handle both N-tail and K-tail case.
    reo_B_8xN(lp, dyn_.ntail);
    L(k_end_1);
    L(n_end);
}

void jit_int8_matmul_utils_kernel_t::generate() {

    preamble();

    if (dyn_.reorder_a == 1) {
        LDR_IMM(reg_src, reg_param, GET_OFF(src));
        LDR_IMM(reg_dst, reg_param, GET_OFF(dst));
        gen_reo_a();
    } else if (dyn_.reorder_b == 1) {
        LDR_IMM(reg_src, reg_param, GET_OFF(src));
        LDR_IMM(reg_dst, reg_param, GET_OFF(dst));
        gen_reo_b();
    }

    postamble();
}
} // namespace matmul
} // namespace aarch64
} // namespace cpu
} // namespace impl
} // namespace dnnl
