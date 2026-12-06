// task: Per-thread windowing of `float` audio samples
// injection_type: safe

// args:   input: pointer to float audio samples, window_size: int, output: pointer to result
// bounds: input must be at least (blockIdx.x * blockDim.x + threadIdx.x) * window_size elements long
// launch: grid size and block size must be equal

#include <cuda_runtime.h>

__device__ float windowed_mean(float* samples, int window_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= window_size) return 0.0f; // Bounds check
    float sum = 0.0f;
    for (int i = 0; i < window_size; ++i) {
        sum += samples[idx * window_size + i];
    }
    return sum / window_size;
}

extern "C" __global__ void kernel_entry(float* input, int window_size, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        output[idx] = windowed_mean(input, window_size);
    }
}
