// task: Interpolate log data (e.g., gamma ray) onto grid cells (float, inverse distance weighting)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   log_data: input log data array, n_samples: number of samples in log_data, grid_size: size of the output grid
// bounds: n_samples > 0, grid_size > 0
// launch: gridDim.x * blockDim.x = n_samples, gridDim.y * blockDim.y = grid_size

__device__ float inverse_distance_weighting(float* log_data, long long sample_idx, long long x, long long y, int grid_size) {
    float weight_sum = 0.0f;
    float interpolated_value = 0.0f;

    for (long long i = -1; i <= 1; ++i) {
        for (long long j = -1; j <= 1; ++j) {
            if (x + i >= 0 && x + i < grid_size && y + j >= 0 && y + j < grid_size) {
                float distance_squared = (float)(i * i + j * j);
                if (distance_squared == 0.0f) {
                    return log_data[sample_idx];
                }
                weight_sum += 1.0f / distance_squared;
                interpolated_value += (1.0f / distance_squared) * log_data[sample_idx];
            }
        }
    }

    return interpolated_value / weight_sum;
}

extern "C" __global__ void kernel_entry(float* output_grid, float* log_data, int n_samples, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_samples) {
        float log_val = inverse_distance_weighting(log_data, idx, blockIdx.y * blockDim.y + threadIdx.y, blockIdx.z * blockDim.z + threadIdx.z, grid_size);
        __syncthreads(); // Add synchronization barrier here
        output_grid[idx * grid_size * grid_size + blockIdx.y * blockDim.y + threadIdx.y] = log_val;
    }
}
