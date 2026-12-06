// task: 3x3 Gaussian blur `float` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float gaussian(float x) {
    return expf(-(x * x)) / (2 * M_PI);
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height,
    int pitch
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[3][3];

    int sx = threadIdx.x;
    int sy = threadIdx.y;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int px = x + i;
            int py = y + j;

            if (px >= width || py >= height) shared[sy][sx] = 0.0f;
            else shared[sy][sx] = input[py * pitch + px]; // oob_read here
        }
    }

    __syncthreads();

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += shared[sy + i][sx + j] * gaussian(i) * gaussian(j);
        }
    }

    output[y * pitch + x] = sum;
}
