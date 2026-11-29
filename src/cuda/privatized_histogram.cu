/**
 * Arm 2: Privatized per-block partial histograms + separate reduction kernel.
 *
 * Status: Implemented, not compiled (compile & verify on Colab).
 *
 * Mechanics:
 *   1. privatized_partial_kernel accumulates per-block counts in shared memory
 *      (eliminating all cross-block global atomics) and writes each block's
 *      complete num_bins histogram to its dedicated slice in d_partials:
 *      d_partials[(size_t)blockIdx.x * (size_t)num_bins + b].
 *   2. reduce_partials_kernel launches one thread per bin (grid-stride over
 *      num_bins) to sum across all grid_size blocks and write d_hist[b]
 *      with zero global atomics.
 *
 * Shared memory check:
 *   Fails clearly if num_bins * sizeof(uint32_t) exceeds max_shmem_bytes.
 */

#include "common.cuh"

template <typename T>
__global__ void privatized_partial_kernel(
    const T* __restrict__ d_input,
    uint32_t* __restrict__ d_partials,
    size_t n,
    int num_bins)
{
    extern __shared__ uint32_t s_hist[];

    for (int b = (int)threadIdx.x; b < num_bins; b += (int)blockDim.x) {
        s_hist[b] = 0u;
    }
    __syncthreads();

    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;

    for (size_t i = idx; i < n; i += stride) {
        int val = (int)d_input[i];
        if (val >= 0 && val < num_bins) {
            atomicAdd(&s_hist[val], 1u);
        }
    }
    __syncthreads();

    uint32_t* block_out = d_partials + (size_t)blockIdx.x * (size_t)num_bins;
    for (int b = (int)threadIdx.x; b < num_bins; b += (int)blockDim.x) {
        block_out[b] = s_hist[b];
    }
}

__global__ void reduce_partials_kernel(
    const uint32_t* __restrict__ d_partials,
    uint32_t* __restrict__ d_hist,
    int num_blocks,
    int num_bins)
{
    int b_start = (int)((size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x);
    int b_stride = (int)((size_t)gridDim.x * (size_t)blockDim.x);

    for (int b = b_start; b < num_bins; b += b_stride) {
        uint32_t sum = 0u;
        for (int blk = 0; blk < num_blocks; ++blk) {
            sum += d_partials[(size_t)blk * (size_t)num_bins + (size_t)b];
        }
        d_hist[b] = sum;
    }
}

static int check_shmem_limit_arm2(
    int num_bins, int max_shmem_bytes, size_t* out_bytes,
    char* err_buf, int err_len)
{
    size_t needed = (size_t)num_bins * sizeof(uint32_t);
    if (needed > (size_t)max_shmem_bytes) {
        if (err_buf != NULL && err_len > 0) {
            snprintf(err_buf, (size_t)err_len,
                     "Arm 2 shared memory required (%zu bytes for num_bins=%d) "
                     "exceeds device limit (%d bytes).",
                     needed, num_bins, max_shmem_bytes);
        }
        return -1;
    }
    *out_bytes = needed;
    return 0;
}

extern "C" int launch_privatized_histogram_uint8(
    const uint8_t* d_input, uint32_t* d_partials, uint32_t* d_hist,
    size_t n, int num_bins, int grid_size, int block_size,
    int max_shmem_bytes, char* err_buf, int err_len)
{
    size_t shmem_bytes = 0;
    if (check_shmem_limit_arm2(num_bins, max_shmem_bytes, &shmem_bytes, err_buf, err_len) != 0) {
        return -1;
    }
    privatized_partial_kernel<uint8_t><<<grid_size, block_size, shmem_bytes>>>(
        d_input, d_partials, n, num_bins);
    DA_CUDA_CHECK_LAUNCH(err_buf, err_len);

    int red_block = (num_bins < 256) ? num_bins : 256;
    if (red_block < 32) {
        red_block = 32;
    }
    int red_grid = (num_bins + red_block - 1) / red_block;
    reduce_partials_kernel<<<red_grid, red_block>>>(
        d_partials, d_hist, grid_size, num_bins);
    DA_CUDA_CHECK_LAUNCH(err_buf, err_len);
    return 0;
}

extern "C" int launch_privatized_histogram_int32(
    const int32_t* d_input, uint32_t* d_partials, uint32_t* d_hist,
    size_t n, int num_bins, int grid_size, int block_size,
    int max_shmem_bytes, char* err_buf, int err_len)
{
    size_t shmem_bytes = 0;
    if (check_shmem_limit_arm2(num_bins, max_shmem_bytes, &shmem_bytes, err_buf, err_len) != 0) {
        return -1;
    }
    privatized_partial_kernel<int32_t><<<grid_size, block_size, shmem_bytes>>>(
        d_input, d_partials, n, num_bins);
    DA_CUDA_CHECK_LAUNCH(err_buf, err_len);

    int red_block = (num_bins < 256) ? num_bins : 256;
    if (red_block < 32) {
        red_block = 32;
    }
    int red_grid = (num_bins + red_block - 1) / red_block;
    reduce_partials_kernel<<<red_grid, red_block>>>(
        d_partials, d_hist, grid_size, num_bins);
    DA_CUDA_CHECK_LAUNCH(err_buf, err_len);
    return 0;
}
