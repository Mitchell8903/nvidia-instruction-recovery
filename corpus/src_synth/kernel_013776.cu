// task: Digital Radiography (DR) image processing, float, noise reduction (bilateral filter)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, w: width, h: height, sigma_s: spatial sigma, sigma_r: range sigma
// bounds: 0 <= x < w, 0 <= y < h, 0 <= src[x + y * w] <= 1.0, 0 <= dst[x + y * w] <= 1.0
// launch: (gridDim.x * blockDim.x) * (gridDim.y * blockDim.y) >= w * h

__device__ float gaussian(float x, float sigma) {
    return expf(-x * x / (2 * sigma * sigma)) / (sigma * sqrtf(2 * M_PI));
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int w, int h, float sigma_s, float sigma_r) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    float sum_w = 0.0f;
    float sum_v = 0.0f;

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                float v_diff = src[nx + ny * w] - src[x + y * w];
                float spatial_weight = gaussian(sqrtf(i * i + j * j), sigma_s);
                float range_weight = gaussian(v_diff, sigma_r);
                float weight = spatial_weight * range_weight;

                sum_w += weight;
                sum_v += src[nx + ny * w] * weight;
            }
        }
    }

    dst[x + y * w] = sum_v / sum_w;
}
