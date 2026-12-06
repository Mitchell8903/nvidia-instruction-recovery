// task: Calculate global `float` maximum precipitation rate.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float max_precip(float a, float b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(const float* precipitations, int n_precipitations, float* result) {
    extern __shared__ float shared_max[];
    int idx = threadIdx.x;
    shared_max[idx] = 0.0f;

    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < n_precipitations) {
        shared_max[idx] = precipitations[global_idx];
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            shared_max[idx] = max_precip(shared_max[idx], shared_max[idx + s]);
        }
        __syncthreads();
    }

    if (idx == 0) {
        result[blockIdx.x] = shared_max[0];
    }
}
