// task: Compute SURF orientation (integral image, float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ integral_image, float* __restrict__ orientations, const char* __restrict__ image_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;

    float gradient_x = 0.0f;
    float gradient_y = 0.0f;

    // Compute gradients using a small neighborhood
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (x + j >= width || y + i >= height) continue;
            long long neighbor_idx = idx + static_cast<long long>(i) * width + j;
            float pixel_value = image_data[neighbor_idx];
            gradient_x += pixel_value * j;
        }
    }

    // Swap read and write without __syncthreads()
    float orientation = atan2(gradient_y, gradient_x);
    if (orientation < 0.0f) orientation += 2.0f * M_PI;

    orientations[idx] = orientation; // Race here
}
