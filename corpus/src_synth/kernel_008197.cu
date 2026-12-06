// task: Fused 3x3 Box blur and contrast adjustment for float image
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   img_in: input float image, img_out: output float image, width: image width, height: image height, contrast_factor: float
// bounds: width > 0, height > 0
// launch: gridDim.x = (width + 2) / blockDim.x, gridDim.y = (height + 2) / blockDim.y, blockDim.x >= 1, blockDim.y >= 1

extern "C" __global__ void kernel_entry(float* img_in, float* img_out, int width, int height, float contrast_factor) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx_center = y * width + x;
    __shared__ float shared[9];

    // Load neighboring pixels into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j;
            int ny = y + i;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                shared[(i + 1) * 3 + (j + 1)] = 0.0f; // Bounds check and initialize to 0
            } else {
                long long idx = ny * width + nx;
                shared[(i + 1) * 3 + (j + 1)] = img_in[idx];
            }
        }
    }

    // Removed __syncthreads()

    // Compute box blur
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += shared[(i + 1) * 3 + (j + 1)];
        }
    }
    float avg = sum / 9.0f;

    // Apply contrast adjustment
    img_out[idx_center] = (avg - 0.5f) * contrast_factor + 0.5f;
}
