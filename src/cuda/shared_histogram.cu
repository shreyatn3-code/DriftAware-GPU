/**
 * Arm 1: Per-block shared-memory histogram + atomicAdd merge to global memory.
 *
 * Status: Implemented, not compiled (compile & verify on Colab).
 *
 * Mechanics:
 *   1. Each block allocates num_bins * sizeof(uint32_t) bytes of dynamic shared
 *      memory and zeroes all bins cooperatively.
 *   2. Threads traverse input via a 64-bit grid-stride loop and accumulate into
 *      shared memory using atomicAdd(&s_hist[val], 1u).
 *   3. After __syncthreads(), non-zero shared bins are merged into d_hist via
 *      global atomicAdd (at most one atomic per bin per block).
 *
 * Shared memory check:
 *   Fails clearly before launch if num_bins * sizeof(uint32_t) exceeds the
 *   device's cudaDevAttrMaxSharedMemoryPerBlock limit.
 */

#include "common.cuh"

template <typename T>
__global__ void shared_histogram_kernel(
    const T* __restrict__ d_input,
    uint32_t* __restrict__ d_hist,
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

    for (int b = (int)threadIdx.x; b < num_bins; b += (int)blockDim.x) {
        uint32_t count = s_hist[b];
        if (count > 0u) {
            atomicAdd(&d_hist[b], count);
        }
    }
}

static int check_shmem_limit(
    int num_bins, int max_shmem_bytes, size_t* out_bytes,
    char* err_buf, int err_len)
{
    size_t needed = (size_t)num_bins * sizeof(uint32_t);
    if (needed > (size_t)max_shmem_bytes) {
        if (err_buf != NULL && err_len > 0) {
            snprintf(err_buf, (size_t)err_len,
                     "Shared memory required (%zu bytes for num_bins=%d) exceeds "
                     "device limit (%d bytes).",
                     needed, num_bins, max_shmem_bytes);
        }
        return -1;
    }
    *out_bytes = needed;
    return 0;
}

extern "C" int launch_shared_histogram_uint8(
    const uint8_t* d_input, uint32_t* d_hist, size_t n, int num_bins,
    int grid_size, int block_size, int max_shmem_bytes,
    char* err_buf, int err_len)
{
    size_t shmem_bytes = 0;
    if (check_shmem_limit(num_bins, max_shmem_bytes, &shmem_bytes, err_buf, err_len) != 0) {
        return -1;
    }
    shared_histogram_kernel<uint8_t><<<grid_size, block_size, shmem_bytes>>>(
        d_input, d_hist, n, num_bins);
    DA_CUDA_CHECK_LAUNCH(err_buf, err_len);
    return 0;
}

extern "C" int launch_shared_histogram_int32(
    const int32_t* d_input, uint32_t* d_hist, size_t n, int num_bins,
    int grid_size, int block_size, int max_shmem_bytes,
    char* err_buf, int err_len)
{
    size_t shmem_bytes = 0;
    if (check_shmem_limit(num_bins, max_shmem_bytes, &shmem_bytes, err_buf, err_len) != 0) {
        return -1;
    }
    shared_histogram_kernel<int32_t><<<grid_size, block_size, shmem_bytes>>>(
        d_input, d_hist, n, num_bins);
    DA_CUDA_CHECK_LAUNCH(err_buf, err_len);
    return 0;
}
