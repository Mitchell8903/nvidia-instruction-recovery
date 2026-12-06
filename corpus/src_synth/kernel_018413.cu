// task: Sigmoid activation (half, out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(char* __restrict__ input, char* __restrict__ output, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width) * height) {
        float val = static_cast<float>(input[idx]);
        float result = sigmoid(val);
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output[idx] = static_cast<char>(result);
    }
}
