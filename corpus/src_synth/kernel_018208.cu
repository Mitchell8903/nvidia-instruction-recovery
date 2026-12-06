// task: Compute distance transform (float32, squared Euclidean, two-pass)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Input image as a 1D array, width: Image width in pixels, height: Image height in pixels
// bounds: width and height must be positive integers
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

__device__ float minDist(float a, float b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float result = 0.0f;

    // Forward pass
    for (long long i = x - 1; i >= 0; --i) {
        result = minDist(result, input[y * width + i]);
    }
    for (long long j = y - 1; j >= 0; --j) {
        result = minDist(result, output[j * width + x]);
    }

    // Remove the sync here to introduce a RAW race
    // __syncthreads();

    // Backward pass
    float prevResult = result;
    for (long long i = x + 1; i < width; ++i) {
        result = minDist(result, input[y * width + i]);
    }
    for (long long j = y + 1; j < height; ++j) {
        result = minDist(result, output[j * width + x]);
    }

    output[y * width + x] = prevResult;
}
