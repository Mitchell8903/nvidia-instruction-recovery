// task: Calculate Average amplitude cube over window, single precision
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input signal, float* - 1D array of amplitude values
// bounds: input size is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x must be equal to input size

__device__ float average(float a, float b) {
    return (a + b) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int window_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long start_idx = idx - window_size / 2;
    const long long end_idx = idx + window_size / 2;

    // Bounds check
    if (idx < window_size / 2 || idx >= gridDim.x * blockDim.x - window_size / 2) {
        output[idx] = 0.0f; // Handle edge cases
        return;
    }

    float sum = 0.0f;
    int count = 0;

    for (long long i = start_idx; i <= end_idx; ++i) {
        if (i >= 0 && i < gridDim.x * blockDim.x) {
            sum += input[i];
            ++count;
        }
    }

    output[idx] = sum / static_cast<float>(count);
}
