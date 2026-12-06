// task: Apply a mass source term due to injection (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data: input data array, out_data: output data array, inject_val: injection value, inject_idx: index of injection
// bounds: in_data and out_data are at least (gridDim.x * blockDim.x) elements long
// launch: gridDim.x * blockDim.x >= 1

__device__ float apply_injection(float* in_data, float* out_data, float inject_val, int inject_idx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == inject_idx) {
        return inject_val;
    } else {
        return in_data[idx];
    }
}

extern "C" __global__ void kernel_entry(float* out_data, float* in_data, float inject_val, int inject_idx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    // Apply injection with divergent thread vulnerability
    if (threadIdx.x < 128) {  // Introduce divergence at the barrier
        __syncthreads();
    }
    out_data[idx] = apply_injection(in_data, out_data, inject_val, inject_idx);
}
