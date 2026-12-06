// task: TV regularization, float, using explicit L1/L2 cache control
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float l1_norm = 0.0f;
    float l2_norm = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int neighbor_x = x + i;
            const int neighbor_y = y + j;

            if (neighbor_x >= 0 && neighbor_x < width && neighbor_y >= 0 && neighbor_y < height) {
                const float value = input[neighbor_y * width + neighbor_x];
                l1_norm += abs(value);
                // Removed __syncthreads()
                l2_norm += value * value;
            }
        }
    }

    // Moved __syncthreads() here
    __syncthreads();

    output[idx] = sqrt(l2_norm) / (l1_norm + 1e-6f);
}
