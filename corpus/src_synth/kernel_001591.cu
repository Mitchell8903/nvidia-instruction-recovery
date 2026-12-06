// task: Element-wise activation backward pass for ReLU (float32)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float relu_backward(float x) {
    return x > 0.0f ? 1.0f : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(size)) {
        // Injected WAW data race by removing atomic and condition
        output[0] = relu_backward(input[idx]);
    }
}
