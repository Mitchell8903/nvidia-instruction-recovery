// task: Update a double precision array using fused multiply-add (y = ax+b)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input array of floats, output: Output array of doubles, scale: Scale factor (float), bias: Bias term (double)
// bounds: None, assumes arrays are large enough to avoid out-of-bounds access.
// launch: Can be launched with any grid and block size.

__device__ double fused_multiply_add(float a, double x, double b) {
    return static_cast<double>(a * x) + b;
}

extern "C" __global__ void kernel_entry(const float* input, double* output, float scale, double bias, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Removed the __syncthreads() to introduce WAR race
        output[idx] = fused_multiply_add(scale, input[idx], bias);
    }
}
