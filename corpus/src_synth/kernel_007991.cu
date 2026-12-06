// task: Compute Non-local Means denoising for float image using __ldg for patch reads
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   img_in: input image data, width: image width, height: image height, radius: search radius, sigma: smoothing parameter
// bounds: width > 0, height > 0, radius >= 0, sigma > 0
// launch: grid-stride loop over pixels, block size must be sufficient to hold a patch centered at any pixel

extern "C" __global__ void kernel_entry(const float* img_in, float* img_out, int width, int height, int radius, float sigma) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float patch[5 * 5]; // Assuming a 5x5 search radius for simplicity

    int patch_center_x = x - radius;
    int patch_center_y = y - radius;

    float sum = 0.0f;
    float weight_sum = 0.0f;

    // Load patch into shared memory
    if (patch_center_x >= 0 && patch_center_x < width && patch_center_y >= 0 && patch_center_y < height) {
        for (int i = -radius; i <= radius; ++i) {
            for (int j = -radius; j <= radius; ++j) {
                int idx = __ldg((const float*)((char*)img_in + (y + i) * width + x + j));
                patch[(i + radius) * 5 + (j + radius)] = idx;
            }
        }
    }

    // Removed the barrier here
    // __syncthreads();

    // Compute denoised value
    for (int i = -radius; i <= radius; ++i) {
        for (int j = -radius; j <= radius; ++j) {
            int ni = y + i;
            int nj = x + j;
            if (ni >= 0 && ni < height && nj >= 0 && nj < width) {
                float patch_value = __ldg((const float*)((char*)img_in + ni * width + nj));
                float diff = patch_value - patch[(i + radius) * 5 + (j + radius)];
                sum += patch_value * exp(-diff * diff / (2.0f * sigma * sigma));
                weight_sum += exp(-diff * diff / (2.0f * sigma * sigma));
            }
        }
    }

    img_out[y * width + x] = sum / weight_sum;
}
