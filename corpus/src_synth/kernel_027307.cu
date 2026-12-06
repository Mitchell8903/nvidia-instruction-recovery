// task: Quantize 8x8 coefficients using a custom non-linear sigmoid function (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input[8*8]: float array of 64 coefficients to quantize; scale: float scaling factor for the sigmoid
// bounds: gridDim.x * blockDim.x >= 64, blockDim.x <= 16
// launch: one block per row with a thread per coefficient

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(float* input, float scale, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64) {
        float value = input[idx] * scale;
        // Removed the synchronization barrier
        output[idx] = sigmoid(value);
    }
}
