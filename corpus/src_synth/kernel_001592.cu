// task: Element-wise activation backward pass for GELU (half precision)
// injection_type: raw_data_race

#include <cuda_runtime.h>
#include <cmath>

__device__ float gelu_backward(float x) {
    return 0.5f * (1.0f + tanh(0.7978845608027351f * (x * 1.4142135623730951f)));
}

extern "C" __global__ void kernel_entry(float* input, float* output, const int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        output[idx] = gelu_backward(input[idx]);
        __syncthreads(); // Add a synchronization barrier here
    }
}
