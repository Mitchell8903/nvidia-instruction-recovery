// task: Fused bias addition and ReLU for float32
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ float relu(float x) {
    return max(0.0f, x);
}

extern "C" __global__ void kernel_entry(const float* input, const float* bias, float* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    // Load data from global memory
    float in_val = input[idx];
    float b_val = bias[idx];

    // Remove __syncthreads()
    output[idx] = relu(in_val + b_val);  // Race condition here

    // __syncthreads() should be here to ensure all writes are visible before reads
}
