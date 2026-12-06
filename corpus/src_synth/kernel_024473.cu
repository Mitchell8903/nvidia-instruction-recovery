// task: Bicubic 2D interpolation for image alignment based on a per-pixel displacement map (float2)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define CLAMP(x, lo, hi) ((x) < (lo) ? (lo) : ((x) > (hi) ? (hi) : (x)))

__device__ float bicubicInterpolate(float* data, int width, int height, float2 uv) {
    float u = uv.x * width;
    float v = uv.y * height;

    int x0 = floor(u);
    int y0 = floor(v);
    int x1 = min(x0 + 1, width - 1);
    int y1 = min(y0 + 1, height - 1);

    float u0 = u - x0;
    float v0 = v - y0;

    float r00 = data[y0 * width + x0];
    float r10 = data[y0 * width + x1];
    float r01 = data[y1 * width + x0];
    float r11 = data[y1 * width + x1];

    __shared__ float s[4][4];
    s[0][0] = r00; s[0][1] = r10;
    s[1][0] = r01; s[1][1] = r11;

    int s_index = threadIdx.x % 2 + (threadIdx.y % 2) * 2;
    if (threadIdx.x < width && threadIdx.y < height) {
        s[2][s_index] = data[threadIdx.y * width + threadIdx.x];
        s[3][s_index] = data[(threadIdx.y + height) % height * width + threadIdx.x];
    }
    __syncthreads();

    if (threadIdx.x >= width || threadIdx.y >= height) return 0.0f;

    float x = u - x0;
    float y = v - y0;

    float f1 = s[2][s_index] * (-x0 + x) * (x0 - x) * (x0 - x + 1) / 6 +
              s[3][s_index] * (-y0 + y) * (y0 - y) * (y0 - y + 1) / 6;

    float f2 = s[2][s_index] * (x0 + 1 - x) * (-x0 + x) * (x0 - x + 1) / 6 +
              s[3][s_index] * (y0 + 1 - y) * (-y0 + y) * (y0 - y + 1) / 6;

    float f3 = s[2][s_index] * (-x0 + x) * (x0 - x) * (-x0 + x + 1) / 6 +
              s[3][s_index] * (-y0 + y) * (y0 - y) * (-y0 + y + 1) / 6;

    float f4 = s[2][s_index] * (x0 + 1 - x) * (-x0 + x) * (-x0 + x + 1) / 6 +
              s[3][s_index] * (y0 + 1 - y) * (-y0 + y) * (-y0 + y + 1) / 6;

    return f1 + f2 + f3 + f4;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float* displacements) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float2 disp = make_float2(displacements[y * width + x * 2], displacements[y * width + x * 2 + 1]);
    float2 uv = make_float2((float)x / width + disp.x, (float)y / height + disp.y);

    if (x % 2 == 0) __syncthreads();

    output[y * width + x] = bicubicInterpolate(input, width, height, uv);
}
