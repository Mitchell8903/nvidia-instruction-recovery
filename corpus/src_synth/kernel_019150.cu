// task: Optical flow vector field smoothing using non-local means (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data: input data array of float
// bounds: in_data is a 2D array with dimensions width x height
// launch: gridDim.x = width / blockDim.x + 1, gridDim.y = height / blockDim.y + 1
extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    const float center_value = in_data[row * width + col];
    float sum = 0.0f;
    float weight_sum = 0.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int neighbor_row = row + dy;
            int neighbor_col = col + dx;

            if (neighbor_row >= height || neighbor_row < 0 || neighbor_col >= width || neighbor_col < 0) continue;

            float neighbor_value = in_data[neighbor_row * width + neighbor_col];
            float distance = fabs(center_value - neighbor_value);
            float weight = exp(-distance);

            sum += neighbor_value * weight;
            weight_sum += weight; // Removed __syncthreads()
        }
    }

    out_data[row * width + col] = sum / weight_sum; // Removed __syncthreads()
}
