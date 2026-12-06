// task: Diagnose `float` atmospheric shortwave heating rate.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *heating_rate, const float *radiation, const float *albedo, int n_points
// bounds: 0 <= i < n_points
// launch: threads_per_block >= 1, blocks_per_grid = (n_points + threads_per_block - 1) / threads_per_block

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float *heating_rate, const float *radiation, const float *albedo, int n_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    heating_rate[idx] = radiation[idx] * (1.0f - albedo[idx]); // Removed __syncthreads()
    heating_rate[idx] = clamp(heating_rate[idx], 0.0f, 1000.0f); // Read races with write
}
