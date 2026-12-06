// task: Evaluate half fitness for a simple quadratic function.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float quadratic(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared_input[256];
    shared_input[threadIdx.x] = input[idx];

    // Removed __syncthreads() here
    output[idx] = 0.5f * quadratic(shared_input[threadIdx.x]);
}
