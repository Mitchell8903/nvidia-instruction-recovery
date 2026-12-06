// task: Mean Shift: Calculate average distance between points and their assigned mode (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* data - input data array
//         float* modes - array to store calculated modes
//         int n_points - number of points
// bounds: n_points is positive
// launch: gridDim.x * blockDim.x >= n_points

__device__ float calculate_distance(float x, float y) {
    return sqrtf(x * x + y * y);
}

extern "C" __global__ void kernel_entry(float* data, float* modes, int n_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    float sum_x = 0.0f;
    float sum_y = 0.0f;
    float count = 0.0f;

    for (int i = 0; i < n_points; ++i) {
        float dx = data[i * 2] - data[idx * 2];
        float dy = data[i * 2 + 1] - data[idx * 2 + 1];
        if (calculate_distance(dx, dy) <= 1.0f) {
            sum_x += data[i * 2];
            sum_y += data[i * 2 + 1];
            ++count;
        }
    }

    // Remove __syncthreads()
    modes[idx * 2] = sum_x / count; // WAR race introduced here
    modes[idx * 2 + 1] = sum_y / count;

    // Synchronize after write to avoid WAR race
    __syncthreads();
}
