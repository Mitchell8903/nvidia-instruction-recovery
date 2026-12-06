// task: Tape saturation simulation (float, non-linear transfer function)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *output - output buffer of size gridDim.x * blockDim.x
// bounds: output array has enough space for all elements in the block
// launch: block size is at least 1

__device__ float tapeSaturation(float x) {
    const float k = 0.5f;
    return (x > 0.0f) ? min(1.0f, x / (1.0f + k * x)) : max(-1.0f, x / (1.0f - k * x));
}

extern "C" __global__ void kernel_entry(float *output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x < 128) {  // Introduce barrier divergence
        output[idx] = tapeSaturation(output[idx]);
    }
}
