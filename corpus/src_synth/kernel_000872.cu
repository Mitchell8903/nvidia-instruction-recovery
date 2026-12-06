// task: Leaky ReLU activation (y = max(alpha*x, x)), float32, out-of-place.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float fmaxf(float a, float b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(float alpha, const float* input, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Remove the if guard to allow multiple threads to write to the same address
    output[idx] = fmaxf(alpha * input[idx], input[idx]);
}
