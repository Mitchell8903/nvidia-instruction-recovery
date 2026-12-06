// task: Bilateral filter 3x3 `float` out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width in pixels, height: image height in pixels
// bounds: src and dst are not aliased, width and height are positive
// launch: grid stride loop over rows, block size 16x16

__device__ float bilateral_filter_pixel(const float* src, int width, int x, int y, float sigma_spatial, float sigma_range) {
    float sum_weight = 0.0f;
    float sum_intensity = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < width) {
                float distance_squared = dx * dx + dy * dy;
                float intensity_diff = src[y * width + x] - src[ny * width + nx];
                float weight = exp(-distance_squared / (2.0f * sigma_spatial * sigma_spatial)) * exp(-(intensity_diff * intensity_diff) / (2.0f * sigma_range * sigma_range));
                sum_weight += weight;
                sum_intensity += weight * src[ny * width + nx];
            }
        }
    }
    return sum_intensity / sum_weight;
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int width, int height, float sigma_spatial, float sigma_range) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        dst[y * width + x] = bilateral_filter_pixel(src, width, x, y, sigma_spatial, sigma_range);
    }
}
