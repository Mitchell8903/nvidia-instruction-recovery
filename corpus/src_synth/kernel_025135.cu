// task: Mean Shift: Compute gradient of the kernel density estimate for float points
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x: input data points (float), h: bandwidth (float), grid_size: number of points (int), n_points: total points in dataset (int)
// bounds: 0 <= i < grid_size, 0 <= j < n_points
// launch: gridDim.x * blockDim.x >= grid_size

__device__ float gaussian(float x) {
    return exp(-0.5f * x * x);
}

extern "C" __global__ void kernel_entry(float* d_x, float h, int grid_size, int n_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    float sum = 0.0f;
    for (int j = 0; j < n_points; ++j) {
        float dx = d_x[j] - d_x[idx];
        sum += gaussian(dx / h);
    }

    // Remove the syncthreads() here to create a WAR race
}
