#ifndef DRIFTAWARE_COMMON_CUH
#define DRIFTAWARE_COMMON_CUH

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

// Dtype codes shared between Python ctypes wrapper and CUDA C API
#define DA_DTYPE_UINT8 0
#define DA_DTYPE_INT32 1

// Arm IDs
#define DA_ARM_GLOBAL_ATOMIC 0
#define DA_ARM_SHARED_MEM 1
#define DA_ARM_PRIVATIZED_REDUCE 2

/**
 * Check a CUDA runtime call; on failure writes a diagnostic into err_buf
 * and returns -1 from the enclosing C API function.
 */
#define DA_CUDA_CHECK(call, err_buf, err_len)                                       \
    do {                                                                            \
        cudaError_t err__ = (call);                                                 \
        if (err__ != cudaSuccess) {                                                 \
            if ((err_buf) != NULL && (err_len) > 0) {                               \
                snprintf((err_buf), (size_t)(err_len),                              \
                         "CUDA error at %s:%d: %s (%d)", __FILE__, __LINE__,        \
                         cudaGetErrorString(err__), (int)err__);                    \
            }                                                                       \
            return -1;                                                              \
        }                                                                           \
    } while (0)

/**
 * Check cudaGetLastError() immediately after kernel launch.
 */
#define DA_CUDA_CHECK_LAUNCH(err_buf, err_len)                                      \
    do {                                                                            \
        cudaError_t err__ = cudaGetLastError();                                     \
        if (err__ != cudaSuccess) {                                                 \
            if ((err_buf) != NULL && (err_len) > 0) {                               \
                snprintf((err_buf), (size_t)(err_len),                              \
                         "CUDA kernel launch error at %s:%d: %s (%d)",              \
                         __FILE__, __LINE__, cudaGetErrorString(err__),             \
                         (int)err__);                                               \
            }                                                                       \
            return -1;                                                              \
        }                                                                           \
    } while (0)

// Kernel launch wrappers implemented in their respective .cu files
int launch_global_atomic_uint8(
    const uint8_t* d_input, uint32_t* d_hist, size_t n, int num_bins,
    int grid_size, int block_size, char* err_buf, int err_len);

int launch_global_atomic_int32(
    const int32_t* d_input, uint32_t* d_hist, size_t n, int num_bins,
    int grid_size, int block_size, char* err_buf, int err_len);

int launch_shared_histogram_uint8(
    const uint8_t* d_input, uint32_t* d_hist, size_t n, int num_bins,
    int grid_size, int block_size, int max_shmem_bytes,
    char* err_buf, int err_len);

int launch_shared_histogram_int32(
    const int32_t* d_input, uint32_t* d_hist, size_t n, int num_bins,
    int grid_size, int block_size, int max_shmem_bytes,
    char* err_buf, int err_len);

int launch_privatized_histogram_uint8(
    const uint8_t* d_input, uint32_t* d_partials, uint32_t* d_hist,
    size_t n, int num_bins, int grid_size, int block_size,
    int max_shmem_bytes, char* err_buf, int err_len);

int launch_privatized_histogram_int32(
    const int32_t* d_input, uint32_t* d_partials, uint32_t* d_hist,
    size_t n, int num_bins, int grid_size, int block_size,
    int max_shmem_bytes, char* err_buf, int err_len);

#ifdef __cplusplus
}
#endif

#endif  // DRIFTAWARE_COMMON_CUH
