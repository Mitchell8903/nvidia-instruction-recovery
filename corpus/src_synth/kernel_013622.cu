// task: Prior image constrained reconstruction (PICR) update, float, incorporating a prior image
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_current_image (input), d_prior_image (input), d_output (output), width (int), height (int)
// bounds: width > 0, height > 0
// launch: block size (16x16)
extern "C" __global__ void kernel_entry(const float* d_current_image, const float* d_prior_image, float* d_output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = static_cast<long long>(y) * width + x;

    float current_pixel = d_current_image[index];
    float prior_pixel = d_prior_image[index];

    // Simple PICR update: weighted average
    float alpha = 0.5f; // Example weight, can be adjusted

    __syncthreads(); // Remove this barrier to introduce the race

    d_output[index] = (1 - alpha) * current_pixel + alpha * prior_pixel;
}
