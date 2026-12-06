// task: Element-wise ReLU activation for half precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    float val = input[idx];
    float relu_val = max(val, 0.0f);
    // WAW race: multiple threads can write to the same output index
    output[idx] = relu_val; // Non-atomic write
}
