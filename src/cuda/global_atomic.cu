/**
 * Arm 0: Global-memory atomicAdd histogram kernel.
 *
 * Status: Implemented, not compiled (compile & verify on Colab).
 *
 * Mechanics:
 *   Each thread traverses the input array with a 64-bit grid-stride loop and
 *   issues atomicAdd(&d_hist[bin], 1u) directly into global memory.
 *   Low contention when data is uniform; suffers severe serialization on hot
 *   bins under extreme skew.
 */

#include "common.cuh"

template <typename T>
__global__ void global_atomic_kernel(
    const T* __restrict__ d_input,
    uint32_t* __restrict__ d_hist,
    size_t n,
    int num_bins)
{
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;

    for (size_t i = idx; i < n; i += stride) {
        int val = (int)d_input[i];
        if (val >= 0 && val < num_bins) {
            atomicAdd(&d_hist[val], 1u);
        }
    }
}

extern "C" int launch_global_atomic_uint8(
    const uint8_t* d_input, uint32_t* d_hist, size_t n, int num_bins,
    int grid_size, int block_size, char* err_buf, int err_len)
{
    global_atomic_kernel<uint8_t><<<grid_size, block_size>>>(
        d_input, d_hist, n, num_bins);
    DA_CUDA_CHECK_LAUNCH(err_buf, err_len);
    return 0;
}

extern "C" int launch_global_atomic_int32(
    const int32_t* d_input, uint32_t* d_hist, size_t n, int num_bins,
    int grid_size, int block_size, char* err_buf, int err_len)
{
    global_atomic_kernel<int32_t><<<grid_size, block_size>>>(
        d_input, d_hist, n, num_bins);
    DA_CUDA_CHECK_LAUNCH(err_buf, err_len);
    return 0;
}
