// task: Sigmoid activation (y = 1 / (1 + exp(-x))), float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Inject WAW data race by replacing atomicAdd with a plain write
    output[0] = sigmoid(input[idx]);
}
