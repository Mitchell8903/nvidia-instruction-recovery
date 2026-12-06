// task: Resize image 0.75x bilinear `float` out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>
#define SRC_WIDTH 64
#define SRC_HEIGHT 64
#define DST_WIDTH (SRC_WIDTH * 3 / 4)
#define DST_HEIGHT (SRC_HEIGHT * 3 / 4)

__device__ float bilinearInterpolate(float* src, int srcWidth, int srcHeight, float x, float y) {
    int x1 = floorf(x);
    int y1 = floorf(y);
    int x2 = ceilf(x);
    int y2 = ceilf(y);

    if (x1 < 0 || x2 >= srcWidth || y1 < 0 || y2 >= srcHeight) return 0.0f;

    float dx = x - x1;
    float dy = y - y1;

    float q11 = src[y1 * srcWidth + x1];
    float q12 = src[y2 * srcWidth + x1];
    float q21 = src[y1 * srcWidth + x2];
    float q22 = src[y2 * srcWidth + x2];

    return (1.0f - dx) * ((1.0f - dy) * q11 + dy * q21) + dx * ((1.0f - dy) * q12 + dy * q22);
}

extern "C" __global__ void kernel_entry(float* src, float* dst) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= DST_WIDTH || y >= DST_HEIGHT) return;

    float u = static_cast<float>(x) / (DST_WIDTH - 1.0f);
    float v = static_cast<float>(y) / (DST_HEIGHT - 1.0f);

    dst[y * DST_WIDTH + x] = bilinearInterpolate(src, SRC_WIDTH, SRC_HEIGHT, u * SRC_WIDTH, v * SRC_HEIGHT); // Removed __syncthreads()
}
