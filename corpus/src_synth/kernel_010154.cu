// task: Calculate a single parameter's sensitivity (float) by rerunning a subset of paths with shifted parameter.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1 / (1 + exp(-x));
}

extern "C" __global__ void kernel_entry(char *x, int n, float dx, float *output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    // Apply shift to the input value
    float shifted_x = static_cast<float>(x[idx]) + dx;

    // Clamp to valid range for sigmoid
    if (shifted_x < -127.5f) shifted_x = -127.5f;
    else if (shifted_x > 127.5f) shifted_x = 127.5f;

    // Compute the sigmoid of the shifted value
    float result = sigmoid(shifted_x);

    // Store the result in global memory without synchronization
    output[idx] = result; // Race condition here
}
