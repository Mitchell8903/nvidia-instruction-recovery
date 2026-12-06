// task: Real-time pitch shifter - pre-analysis frame windowing (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - input signal, windowSize: int - size of the window, stride: int - step between windows
// bounds: 0 <= windowSize <= blockDim.x * gridDim.x, 0 <= stride <= windowSize
// launch: gridDim.x * blockDim.x >= windowSize

__device__ void applyWindow(float* input, float* output, int windowSize) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < windowSize) {
        output[index] = input[index] * 0.5f; // Removed barrier here
        output[index] -= sin(2.0f * M_PI * index / windowSize) * 0.5f; // Now reading and writing to the same location without a barrier
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int windowSize, int stride) {
    applyWindow(input + blockIdx.x * stride, output + blockIdx.x * windowSize, windowSize);
}
