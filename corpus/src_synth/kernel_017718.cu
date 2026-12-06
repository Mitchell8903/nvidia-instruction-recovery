// task: Apply Gaussian blur to 2D cost map for smoothing (float, shared memory).
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input cost map, out: output cost map, width: map width, height: map height, sigma: blur parameter
// bounds: in and out must be of equal dimensions; width and height must be multiples of 16; sigma > 0
// launch: gridDim.x = (width + 31) / 16; blockDim.x = 16; gridDim.y = (height + 31) / 16; blockDim.y = 16

__device__ float gaussian(float x, float sigma) {
    return exp(-(x * x) / (2 * sigma * sigma)) / (sigma * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int width, int height, float sigma) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int row_size = width;

    if (idx >= width || idy >= height) return;

    __shared__ float shared_in[16][16];

    // Load data into shared memory
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int x = idx + i;
            int y = idy + j;
            if (x >= 0 && x < width && y >= 0 && y < height) {
                shared_in[i + 2][j + 2] = in[y * row_size + x];
            } else {
                shared_in[i + 2][j + 2] = 0.0f;
            }
        }
    }

    __syncthreads();

    // Apply Gaussian blur
    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            float weight = gaussian(i, sigma);
            sum += shared_in[i + 2][j + 2] * weight;
        }
    }

    out[idy * row_size + idx] = sum;
}
