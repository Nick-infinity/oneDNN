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

#ifndef CPU_AARCH64_MATMUL_JIT_INT8_KERNEL_TYPES_HPP
#define CPU_AARCH64_MATMUL_JIT_INT8_KERNEL_TYPES_HPP

namespace dnnl {
namespace impl {
namespace cpu {
namespace aarch64 {
namespace matmul {

enum jit_int8_broadcast_t {
    none = 0,
    per_tensor = 1,
    per_m = 2,
    per_n = 3,
    per_k = 4,
};

/**
 * @brief Holds dynamic values for reordering kernels.
 *
 * These values are determined at runtime and are used to configure the
 * behavior of the JIT-generated reordering (packing) kernels for matrices
 * A (source) and B (weights).
 */
struct dyn_vals_t {
    int f = 0;
    dim_t M = 0;
    dim_t K = 0;
    dim_t N = 0;
    dim_t B = 0;
    int is_s8 = 0, is_u8 = 0;
    int mtail, ktail, ntail, m_blk, k_blk, n_blk;
    int get_min_max = 0, reorder_a = 0, reorder_b = 0, cal_src = 0;
    int is_mtail = 0, is_ktail = 0;
    int sve_len = 32;
};

/**
 * @brief Parameters passed to the JIT-generated reordering kernels.
 *
 * This structure is populated and passed to the reordering kernels generated
 * by `jit_int8_matmul_utils_kernel_t`. It contains pointers to source and
 * destination buffers, loop bounds, and tail flags for the packing operation.
 */
struct dyn_params_t {
    const float *dyn_src;
    const int8_t *src;
    int8_t *dst;
    float *max, *min;
    int *nk, *nm, *nn;
    int *tl, *mtl, *ntl;
};

/**
 * @brief Configuration for the BRGeMM (Batch-Reduce GEMM) int8 kernel.
 *
 * This struct holds all the semi-static parameters required by the JIT kernel
 * to generate the appropriate matmul code. It defines blocking strategies,
 * dimension tails, and quantization parameters. An instance of this struct is
 * created for each unique kernel configuration (e.g., with/without tails).
 */
struct brg_int8_t {
    int M, K, N;
    // The m_blk, n_blk, and k_blk values define the fundamental tile sizes
    // for data packing and processing in the microkernel. These are chosen to
    // align with the SVE architecture and the `mmla` instructions.
    // m_blk: Height of the micro-panel from matrix A. Set to 8.
    const int m_blk = 8;
    // n_blk: Width of the micro-panel from matrix B. Set to 4 for SVE-256,
    // 2 for SVE-128. This corresponds to processing 4/2 output columns at once
    // within a single vector register group.
    int n_blk = 4;
    // k_blk: The reduction dimension (inner dimension) block size. Set to 8.
    // Data is packed into tiles of size m_blk x k_blk for A and k_blk x n_blk for B.
    const int k_blk = 8;
    // sve_len: Detected SVE vector length in bytes (16 for SVE-128, 32 for SVE-256)
    int sve_len = 32;
    // rd_block: Unroll factor for the loop over the K dimension within the
    // main kernel. The microkernel is called `rd_block` times. Total K processed
    // per macro-kernel call is `rd_block * k_blk`.
    // bd_block: Blocking size for the M dimension. The microkernel processes
    // `bd_block` / 2 pairs of rows from matrix A at a time.
    // For SVE-256: bd_block=8 (4 row pairs) is optimal
    // For SVE-128: bd_block=6 (3 row pairs) allows higher ld_block
    const int rd_block = 4;
    int bd_block = 8;
    // ld_block: Represents the number of SVE vector registers used to load
    // columns from the packed matrix B. For SVE-256, each register holds 32
    // bytes. With k_blk=8, a register can hold data for 32/8 = 4 columns (which
    // matches n_blk). `ld_block` can be up to 6, meaning the microkernel can
    // process up to 6 * 4 = 24 columns of the output matrix C at once.
    int ld_block = 6;
    int na, nb;
    int m_tail, n_tail, k_tail;
    int is_m_tail, is_k_tail, is_n_tail, is_zp_cal;
    int dst_dt_sz;
    bool is_s8, is_u8_s8;
    bool is_bias;
    bool with_scales;
    bool with_dst_scales;
    bool is_oc_scales;
    jit_int8_broadcast_t zp_type_a = jit_int8_broadcast_t::none;
    jit_int8_broadcast_t zp_type_b = jit_int8_broadcast_t::none;
    jit_int8_broadcast_t zp_type_c = jit_int8_broadcast_t::none;
    bool is_zp_b_int8 = false;
    // Flag to indicate if weights need to be reordered. If false, it's assumed
    // that weights are already in the required packed format.
    bool b_reo = true;
    data_type_t zp_b_dt;
    dim_t B;
};

/**
 * @brief Parameters passed to the main JIT-generated matmul kernel at execution time.
 *
 * This structure is populated by the `execute` function and passed to the main
 * matmul kernel. It contains pointers to all necessary data buffers (source,
 * weights, destination, bias, scales, zero points) and runtime parameters like
 * loop bounds for the current work item.
 */
struct call_params_t {
    const uint8_t *src, *wei;
    float *dst;
    const float *bias, *scales, *dst_scales;
    dim_t M, K, N;
    char *buf_B_ptr_;
    int *na, *nb;
    const int32_t *src_zero_point, *wei_zero_point, *dst_zero_point;
    const int8_t *wei_zero_point_buf;
    float *zp_a_ptr, *zp_b_ptr;
};

} // namespace matmul
} // namespace aarch64
} // namespace cpu
} // namespace impl
} // namespace dnnl
#endif
