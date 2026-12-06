// task: Select a subset of paths (double) based on a boolean mask in global memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   g_mask - boolean mask array [n], g_paths - input paths array [n], g_result - output paths array [n]
// bounds: n >= 1
// launch: blockDim.x = 256, gridDim.x = (n + 255) / 256

extern "C" __global__ void kernel_entry(const bool* g_mask, const double* g_paths, double* g_result, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && g_mask[idx]) {
        g_result[idx] = g_paths[idx]; // Race condition here due to missing __syncthreads()
    } else {
        g_result[idx] = 0.0; // Initialize to zero for paths not selected
    }
}
