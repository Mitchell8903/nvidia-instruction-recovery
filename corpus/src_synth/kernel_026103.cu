// task: Update proposal distribution parameters for Adaptive M-H (double, matrix inversion)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   double* h_params - host pointer to parameter array
// bounds: h_params is a valid pointer and has at least 4 elements
// launch: grid size must be 1, block size must be 1

__device__ void updateParams(double* params) {
    long long idx = threadIdx.x;
    params[idx] += __ldg(params + idx); // Removed atomicAdd to introduce WAW race
}

extern "C" __global__ void kernel_entry(double* h_params, double* d_params) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx == 0) {
        updateParams(d_params);
    }
}
