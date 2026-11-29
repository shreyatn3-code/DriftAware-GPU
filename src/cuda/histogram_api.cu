/**
 * Common C API for DriftAware GPU histogram benchmarking via Python ctypes.
 *
 * Status: Implemented, not compiled (compile & verify on Colab).
 *
 * Timing policy:
 *   - kernel_ms excludes cudaMemsetAsync(d_hist, 0, ...) and H2D/D2H transfers.
 *   - memset_ms measures cudaMemsetAsync(d_hist, 0, ...) separately.
 *   - e2e_ms = h2d_ms + memset_ms + kernel_ms + d2h_ms (computed by Python caller).
 *   - Input buffer stays on device across warmup and repeats in da_run_arm().
 */

#include "common.cuh"
#include <string.h>

typedef struct {
    int initialized;
    int num_bins;
    int dtype_code;
    size_t max_n;
    int block_size;
    int grid_size;
    int max_shmem_bytes;
    int cc_major;
    int cc_minor;
    char gpu_name[256];

    void* d_input;
    uint32_t* d_hist;
    uint32_t* d_partials;

    cudaEvent_t ev_start;
    cudaEvent_t ev_mid;
    cudaEvent_t ev_stop;
} DaState;

static DaState g_state = {0};

static size_t dtype_elem_size(int dtype_code) {
    return (dtype_code == DA_DTYPE_UINT8) ? sizeof(uint8_t) : sizeof(int32_t);
}

extern "C" void da_free(void) {
    if (g_state.d_input != NULL) {
        cudaFree(g_state.d_input);
        g_state.d_input = NULL;
    }
    if (g_state.d_hist != NULL) {
        cudaFree(g_state.d_hist);
        g_state.d_hist = NULL;
    }
    if (g_state.d_partials != NULL) {
        cudaFree(g_state.d_partials);
        g_state.d_partials = NULL;
    }
    if (g_state.initialized) {
        cudaEventDestroy(g_state.ev_start);
        cudaEventDestroy(g_state.ev_mid);
        cudaEventDestroy(g_state.ev_stop);
    }
    memset(&g_state, 0, sizeof(g_state));
}

extern "C" int da_init(
    int num_bins,
    int dtype_code,
    size_t max_n,
    int block_size,
    int grid_size,
    char* err_buf,
    int err_len)
{
    da_free();

    if (num_bins < 2) {
        snprintf(err_buf, (size_t)err_len, "num_bins must be >= 2, got %d", num_bins);
        return -1;
    }
    if (dtype_code != DA_DTYPE_UINT8 && dtype_code != DA_DTYPE_INT32) {
        snprintf(err_buf, (size_t)err_len, "Unsupported dtype_code %d", dtype_code);
        return -1;
    }
    if (dtype_code == DA_DTYPE_UINT8 && num_bins > 256) {
        snprintf(err_buf, (size_t)err_len,
                 "uint8 dtype supports at most 256 bins, got %d", num_bins);
        return -1;
    }
    if (max_n == 0 || block_size <= 0 || grid_size <= 0) {
        snprintf(err_buf, (size_t)err_len,
                 "Invalid dimensions: max_n=%zu, block_size=%d, grid_size=%d",
                 max_n, block_size, grid_size);
        return -1;
    }

    int dev = 0;
    DA_CUDA_CHECK(cudaGetDevice(&dev), err_buf, err_len);

    cudaDeviceProp prop;
    DA_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev), err_buf, err_len);

    int max_shmem = 0;
    DA_CUDA_CHECK(
        cudaDeviceGetAttribute(&max_shmem, cudaDevAttrMaxSharedMemoryPerBlock, dev),
        err_buf, err_len);

    size_t shmem_needed = (size_t)num_bins * sizeof(uint32_t);
    if (shmem_needed > (size_t)max_shmem) {
        snprintf(err_buf, (size_t)err_len,
                 "num_bins=%d requires %zu bytes shared memory, exceeding device limit %d bytes.",
                 num_bins, shmem_needed, max_shmem);
        return -1;
    }

    size_t input_bytes = max_n * dtype_elem_size(dtype_code);
    size_t hist_bytes = (size_t)num_bins * sizeof(uint32_t);
    size_t partial_bytes = (size_t)grid_size * (size_t)num_bins * sizeof(uint32_t);

    DA_CUDA_CHECK(cudaMalloc(&g_state.d_input, input_bytes), err_buf, err_len);
    if (cudaMalloc(&g_state.d_hist, hist_bytes) != cudaSuccess) {
        da_free();
        snprintf(err_buf, (size_t)err_len, "cudaMalloc failed for d_hist (%zu bytes)", hist_bytes);
        return -1;
    }
    if (cudaMalloc(&g_state.d_partials, partial_bytes) != cudaSuccess) {
        da_free();
        snprintf(err_buf, (size_t)err_len, "cudaMalloc failed for d_partials (%zu bytes)", partial_bytes);
        return -1;
    }

    DA_CUDA_CHECK(cudaEventCreate(&g_state.ev_start), err_buf, err_len);
    DA_CUDA_CHECK(cudaEventCreate(&g_state.ev_mid), err_buf, err_len);
    DA_CUDA_CHECK(cudaEventCreate(&g_state.ev_stop), err_buf, err_len);

    g_state.initialized = 1;
    g_state.num_bins = num_bins;
    g_state.dtype_code = dtype_code;
    g_state.max_n = max_n;
    g_state.block_size = block_size;
    g_state.grid_size = grid_size;
    g_state.max_shmem_bytes = max_shmem;
    g_state.cc_major = prop.major;
    g_state.cc_minor = prop.minor;
    snprintf(g_state.gpu_name, sizeof(g_state.gpu_name), "%s", prop.name);
    return 0;
}

extern "C" int da_upload_chunk(
    const void* host_ptr,
    size_t n,
    double* h2d_ms_out,
    char* err_buf,
    int err_len)
{
    if (!g_state.initialized) {
        snprintf(err_buf, (size_t)err_len, "da_init() must be called before da_upload_chunk().");
        return -1;
    }
    if (host_ptr == NULL || n == 0 || n > g_state.max_n) {
        snprintf(err_buf, (size_t)err_len,
                 "Invalid upload request: host_ptr=%p, n=%zu, max_n=%zu",
                 host_ptr, n, g_state.max_n);
        return -1;
    }
    size_t bytes = n * dtype_elem_size(g_state.dtype_code);
    DA_CUDA_CHECK(cudaEventRecord(g_state.ev_start, 0), err_buf, err_len);
    DA_CUDA_CHECK(cudaMemcpy(g_state.d_input, host_ptr, bytes, cudaMemcpyHostToDevice),
                  err_buf, err_len);
    DA_CUDA_CHECK(cudaEventRecord(g_state.ev_stop, 0), err_buf, err_len);
    DA_CUDA_CHECK(cudaEventSynchronize(g_state.ev_stop), err_buf, err_len);

    float elapsed_ms = 0.0f;
    DA_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, g_state.ev_start, g_state.ev_stop),
                  err_buf, err_len);
    if (h2d_ms_out != NULL) {
        *h2d_ms_out = (double)elapsed_ms;
    }
    return 0;
}

static int dispatch_arm(int arm, size_t n, char* err_buf, int err_len) {
    int nb = g_state.num_bins;
    int gs = g_state.grid_size;
    int bs = g_state.block_size;
    int sh = g_state.max_shmem_bytes;

    if (arm == DA_ARM_GLOBAL_ATOMIC) {
        if (g_state.dtype_code == DA_DTYPE_UINT8) {
            return launch_global_atomic_uint8(
                (const uint8_t*)g_state.d_input, g_state.d_hist, n, nb, gs, bs, err_buf, err_len);
        }
        return launch_global_atomic_int32(
            (const int32_t*)g_state.d_input, g_state.d_hist, n, nb, gs, bs, err_buf, err_len);
    } else if (arm == DA_ARM_SHARED_MEM) {
        if (g_state.dtype_code == DA_DTYPE_UINT8) {
            return launch_shared_histogram_uint8(
                (const uint8_t*)g_state.d_input, g_state.d_hist, n, nb, gs, bs, sh, err_buf, err_len);
        }
        return launch_shared_histogram_int32(
            (const int32_t*)g_state.d_input, g_state.d_hist, n, nb, gs, bs, sh, err_buf, err_len);
    } else if (arm == DA_ARM_PRIVATIZED_REDUCE) {
        if (g_state.dtype_code == DA_DTYPE_UINT8) {
            return launch_privatized_histogram_uint8(
                (const uint8_t*)g_state.d_input, g_state.d_partials, g_state.d_hist,
                n, nb, gs, bs, sh, err_buf, err_len);
        }
        return launch_privatized_histogram_int32(
            (const int32_t*)g_state.d_input, g_state.d_partials, g_state.d_hist,
            n, nb, gs, bs, sh, err_buf, err_len);
    }

    snprintf(err_buf, (size_t)err_len, "Unknown arm ID %d (expected 0, 1, or 2)", arm);
    return -1;
}

extern "C" int da_run_arm(
    int arm,
    size_t n,
    int warmup,
    int repeats,
    float* out_kernel_ms,
    float* out_memset_ms,
    char* err_buf,
    int err_len)
{
    if (!g_state.initialized) {
        snprintf(err_buf, (size_t)err_len, "da_init() must be called before da_run_arm().");
        return -1;
    }
    if (n == 0 || n > g_state.max_n) {
        snprintf(err_buf, (size_t)err_len, "Invalid n=%zu (max_n=%zu)", n, g_state.max_n);
        return -1;
    }
    if (warmup < 0 || repeats <= 0 || out_kernel_ms == NULL) {
        snprintf(err_buf, (size_t)err_len, "Invalid warmup=%d, repeats=%d, or NULL buffer", warmup, repeats);
        return -1;
    }

    size_t hist_bytes = (size_t)g_state.num_bins * sizeof(uint32_t);

    for (int w = 0; w < warmup; ++w) {
        DA_CUDA_CHECK(cudaMemsetAsync(g_state.d_hist, 0, hist_bytes, 0), err_buf, err_len);
        if (dispatch_arm(arm, n, err_buf, err_len) != 0) {
            return -1;
        }
        DA_CUDA_CHECK(cudaDeviceSynchronize(), err_buf, err_len);
    }

    for (int r = 0; r < repeats; ++r) {
        DA_CUDA_CHECK(cudaEventRecord(g_state.ev_start, 0), err_buf, err_len);
        DA_CUDA_CHECK(cudaMemsetAsync(g_state.d_hist, 0, hist_bytes, 0), err_buf, err_len);
        DA_CUDA_CHECK(cudaEventRecord(g_state.ev_mid, 0), err_buf, err_len);

        if (dispatch_arm(arm, n, err_buf, err_len) != 0) {
            return -1;
        }

        DA_CUDA_CHECK(cudaEventRecord(g_state.ev_stop, 0), err_buf, err_len);
        DA_CUDA_CHECK(cudaEventSynchronize(g_state.ev_stop), err_buf, err_len);

        float memset_ms = 0.0f;
        float kernel_ms = 0.0f;
        DA_CUDA_CHECK(cudaEventElapsedTime(&memset_ms, g_state.ev_start, g_state.ev_mid),
                      err_buf, err_len);
        DA_CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, g_state.ev_mid, g_state.ev_stop),
                      err_buf, err_len);

        out_kernel_ms[r] = kernel_ms;
        if (out_memset_ms != NULL) {
            out_memset_ms[r] = memset_ms;
        }
    }
    return 0;
}

extern "C" int da_download_hist(
    uint32_t* host_hist_out,
    double* d2h_ms_out,
    char* err_buf,
    int err_len)
{
    if (!g_state.initialized) {
        snprintf(err_buf, (size_t)err_len, "da_init() must be called before da_download_hist().");
        return -1;
    }
    if (host_hist_out == NULL) {
        snprintf(err_buf, (size_t)err_len, "host_hist_out is NULL");
        return -1;
    }
    size_t hist_bytes = (size_t)g_state.num_bins * sizeof(uint32_t);
    DA_CUDA_CHECK(cudaEventRecord(g_state.ev_start, 0), err_buf, err_len);
    DA_CUDA_CHECK(cudaMemcpy(host_hist_out, g_state.d_hist, hist_bytes, cudaMemcpyDeviceToHost),
                  err_buf, err_len);
    DA_CUDA_CHECK(cudaEventRecord(g_state.ev_stop, 0), err_buf, err_len);
    DA_CUDA_CHECK(cudaEventSynchronize(g_state.ev_stop), err_buf, err_len);

    float elapsed_ms = 0.0f;
    DA_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, g_state.ev_start, g_state.ev_stop),
                  err_buf, err_len);
    if (d2h_ms_out != NULL) {
        *d2h_ms_out = (double)elapsed_ms;
    }
    return 0;
}

extern "C" int da_get_device_info(
    char* gpu_name_buf,
    int name_len,
    int* max_shmem_out,
    int* cc_major_out,
    int* cc_minor_out)
{
    if (!g_state.initialized) {
        return -1;
    }
    if (gpu_name_buf != NULL && name_len > 0) {
        snprintf(gpu_name_buf, (size_t)name_len, "%s", g_state.gpu_name);
    }
    if (max_shmem_out != NULL) {
        *max_shmem_out = g_state.max_shmem_bytes;
    }
    if (cc_major_out != NULL) {
        *cc_major_out = g_state.cc_major;
    }
    if (cc_minor_out != NULL) {
        *cc_minor_out = g_state.cc_minor;
    }
    return 0;
}
