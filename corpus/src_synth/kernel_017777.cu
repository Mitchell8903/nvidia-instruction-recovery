// task: Smooth 2D height map using bilateral filter (float, shared memory).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float gaussian(float d, float sigma) {
    return exp(-0.5 * d * d / (sigma * sigma)) / (sigma * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, int radius, float (*weight_func)(float)) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    float weight_sum = 0.0f;

    __shared__ float shared[17][17];

    for (int i = -radius; i <= radius; ++i) {
        int sx = x + i;
        if (sx < 0 || sx >= width) continue;

        for (int j = -radius; j <= radius; ++j) {
            int sy = y + j;
            if (sy < 0 || sy >= height) continue;

            shared[i + radius][j + radius] = src[sy * width + sx];
        }
    }

    __syncthreads();

    for (int i = -radius; i <= radius; ++i) {
        int sx = x + i;
        if (sx < 0 || sx >= width) continue;

        for (int j = -radius; j <= radius; ++j) {
            int sy = y + j;
            if (sy < 0 || sy >= height) continue;

            float d = fabs(shared[i + radius][j + radius] - src[y * width + x]);
            float w = weight_func(d);
            sum += shared[i + radius][j + radius] * w;
            weight_sum += w;
        }
    }

    dst[y * width + x] = sum / weight_sum;
}
