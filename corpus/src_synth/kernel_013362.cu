// task: Apply a bilateral filter to a 2D grayscale image (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_img - input grayscale image (float), out_img - output grayscale image (float), width - width of the image, height - height of the image, sigma_spatial - spatial standard deviation for bilateral filter, sigma_range - range standard deviation for bilateral filter
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop over pixels, block size should be a multiple of the neighborhood radius plus one in both dimensions
extern "C" __global__ void kernel_entry(float* in_img, float* out_img, int width, int height, float sigma_spatial, float sigma_range) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - blockDim.x / 2;
    const int y = blockIdx.y * blockDim.y + threadIdx.y - blockDim.y / 2;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    float sum_weight = 0.0f;
    float sum_intensity = 0.0f;

    for (int dy = -blockDim.y / 2; dy <= blockDim.y / 2; ++dy) {
        for (int dx = -blockDim.x / 2; dx <= blockDim.x / 2; ++dx) {
            const int nx = x + dx;
            const int ny = y + dy;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            float distance_squared = dx * dx + dy * dy;
            float intensity_diff = in_img[y * width + x] - in_img[ny * width + nx];

            float weight_spatial = exp(-distance_squared / (2.0f * sigma_spatial * sigma_spatial));
            float weight_range = exp(-intensity_diff * intensity_diff / (2.0f * sigma_range * sigma_range));

            sum_weight += weight_spatial * weight_range;
            sum_intensity += weight_spatial * weight_range * in_img[ny * width + nx];
        }
    }

    out_img[y * width + x] = sum_intensity / sum_weight; // Race condition here
}
