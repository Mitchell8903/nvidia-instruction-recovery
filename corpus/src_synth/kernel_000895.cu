// task: Activation chain: ReLU then Sigmoid, float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float relu(float x) {
    return max(x, 0.0f);
}

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size)) {
        float value = relu(input[idx]);
        __syncthreads(); // Remove this barrier
        output[idx] = sigmoid(value);
    }
}
