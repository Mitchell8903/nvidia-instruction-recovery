// task: Apply Sigmoid activation to a float embedding vector
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ inline float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }
    float val = sigmoid(input[idx]);
    output[idx] = val; // Removed __syncthreads()
}
