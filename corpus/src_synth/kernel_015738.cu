// task: Update `double` cloud liquid water content from evaporation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   *d_lwc: pointer to cloud liquid water content array (double)
// bounds: grid size must be less than or equal to 1024
// launch: each thread updates one element of d_lwc

__device__ double evaporation(double current_lwc, float temperature) {
    // Simplified evaporation model
    return current_lwc * (1.0 - exp(-0.01 * temperature));
}

extern "C" __global__ void kernel_entry(double* d_lwc, float temperature) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Bounds check
    if (idx < 0 || idx >= (long long)(gridDim.x * blockDim.x)) return;

    // Shared memory for synchronization
    __shared__ double s_lwc[128];
    s_lwc[threadIdx.x] = d_lwc[idx];
    __syncthreads();

    // Update liquid water content
    s_lwc[threadIdx.x] = evaporation(s_lwc[threadIdx.x], temperature);
    __syncthreads();

    // Write back to global memory (OOB write)
    d_lwc[idx + 1] = s_lwc[threadIdx.x]; // OOB WRITE VULNERABILITY
}
