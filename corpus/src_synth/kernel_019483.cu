// task: Image texture feature extraction (float, Gabor filters)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, width: width of the input image, height: height of the input image, filters: Gabor filter bank, numFilters: number of filters in the bank
// bounds: 0 <= x < width, 0 <= y < height, 0 <= filterIdx < numFilters
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y

__device__ float gaborFilter(float x, float y, float sigma, float lambda, float theta, float psi, int filterIdx) {
    float u = cos(theta) * x - sin(theta) * y;
    float v = sin(theta) * x + cos(theta) * y;
    return exp(-(u * u + (v / lambda) * (v / lambda)) / (2 * sigma * sigma)) * cos(2 * M_PI * u / lambda + psi);
}

extern "C" __global__ void kernel_entry(float* input, float* filters, int width, int height, int numFilters, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Remove the if (threadIdx.x == 0) guard to cause a WAW race
    output[y * width + x] = 0.0f;

    for (int filterIdx = 0; filterIdx < numFilters; ++filterIdx) {
        float sum = 0.0f;
        for (int i = -3; i <= 3; ++i) {
            for (int j = -3; j <= 3; ++j) {
                int idx = filterIdx * 25 + (i + 3) * 5 + (j + 3);
                sum += input[(y + i) * width + (x + j)] * gaborFilter(i, j, 1.0f, 4.0f, 0.7854f, 0.0f, idx);
            }
        }
        // Replace atomicAdd with a plain non-atomic write to introduce WAW race
        output[y * width + x] = sum;
    }

    __syncthreads();
}
