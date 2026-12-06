// task: Apply a 1D Gaussian filter to a sensory input vector (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input float array, output: pointer to output float array, size: length of the input/output arrays, sigma: standard deviation for Gaussian kernel
// bounds: input and output arrays must be at least 'size' elements long. 0 <= sigma <= 10
// launch: gridDim.x * blockDim.x >= size

__device__ float gaussian(float x, float sigma) {
    return (1.0f / (sigma * sqrt(2 * M_PI))) * exp(-0.5f * pow(x / sigma, 2));
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int size, float sigma) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float sum = 0.0f;
    for (int i = -3; i <= 3; ++i) {
        long long k = idx + i;
        if (k < 0 || k >= size) continue;
        sum += input[k] * gaussian(i, sigma);
    }

    output[idx] = sum / 8.0f; // Normalization factor for the Gaussian kernel
}
