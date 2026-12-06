// task: Float 1D Spectral Rolloff calculation
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: Pointer to the input audio data (float)
// bounds: input must be non-null, size > 0, index >= 0 and < size
// launch: grid-stride loop; any valid grid/block size

__device__ float rolloff_index(const float* input, int size, float threshold) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += input[i];
    }
    float target = sum * threshold;
    sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += input[i];
        if (sum >= target) {
            return static_cast<float>(i);
        }
    }
    return static_cast<float>(size - 1);
}

extern "C" __global__ void kernel_entry(const float* input, int size, float threshold, float* output) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        output[index] = rolloff_index(input, size, threshold);
    }
}
