// task: Apply a tremolo to a generated sine wave (float, fused op)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   samples[output]: output buffer for the sine wave with tremolo effect
// bounds: grid size is equal to block size; each thread computes one sample
// launch: gridDim.x * blockDim.x must be equal to the number of samples

__device__ float apply_tremolo(float value, float time) {
    return value * (1.0f + 0.5f * sin(2.0f * 3.141592653589793f * time));
}

extern "C" __global__ void kernel_entry(float* samples, float frequency, float amplitude) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        float time = static_cast<float>(idx) / frequency;
        float sample = amplitude * sin(2.0f * 3.141592653589793f * time);
        // Introduce a WAW data race by removing the atomic add
        samples[idx] = apply_tremolo(sample, time);
    }
}
