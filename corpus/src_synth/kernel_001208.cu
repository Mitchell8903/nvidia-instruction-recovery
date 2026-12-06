// task: Log Sigmoid activation (y = log(1 / (1 + exp(-x)))), float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    float x = input[idx];
    float y = sigmoid(x);
    output[idx] = y; // Removed atomicity by replacing with a plain write
}
