// task: Apply Sigmoid activation (float, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(float* output, const float* input, size_t n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    if (threadIdx.x < 128) { // Introduce barrier divergence
        __syncthreads();
    }

    output[i] = sigmoid(input[i]);
}
