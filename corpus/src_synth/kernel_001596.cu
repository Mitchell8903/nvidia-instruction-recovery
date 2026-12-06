// task: Element-wise Sigmoid activation for half precision
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(char* output, const char* input, int width, int height) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= static_cast<long long>(width) * height) { // Change to out-of-bounds read
        float value = static_cast<float>(input[index]);
        output[index] = static_cast<char>(sigmoid(value));
    }
}
