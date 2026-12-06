// task: Interpolate 2D surface observations onto a regular grid using inverse distance weighting with shared memory (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   obs_x: float*, x coordinates of observations
//         obs_y: float*, y coordinates of observations
//         obs_z: float*, z values of observations
//         grid_x: float*, x coordinates of the target grid
//         grid_y: float*, y coordinates of the target grid
//         grid_z: float*, output array for interpolated values
// bounds: 0 <= i < num_obs, 0 <= j < num_grid
// launch:<<<num_blocks, threads_per_block>>>(obs_x, obs_y, obs_z, grid_x, grid_y, grid_z, num_obs, num_grid)

extern "C" __global__ void kernel_entry(float* obs_x, float* obs_y, float* obs_z,
                                        float* grid_x, float* grid_y, float* grid_z,
                                        int num_obs, int num_grid) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_grid) return;

    __shared__ float shared_obs_x[256], shared_obs_y[256], shared_obs_z[256];
    int local_idx = threadIdx.x % 256;
    if (threadIdx.x < num_obs && local_idx < num_obs) {
        shared_obs_x[local_idx] = obs_x[local_idx];
        shared_obs_y[local_idx] = obs_y[local_idx];
        shared_obs_z[local_idx] = obs_z[local_idx];
    }
    __syncthreads();

    float x = grid_x[idx];
    float y = grid_y[idx];
    float z_interpolated = 0.0f;
    float sum_weights = 0.0f;

    for (int i = 0; i < num_obs; ++i) {
        float dx = shared_obs_x[i] - x;
        float dy = shared_obs_y[i] - y;
        float dist_squared = dx * dx + dy * dy;
        if (dist_squared > 1e-6f) {
            float weight = 1.0f / dist_squared;
            z_interpolated += weight * shared_obs_z[i];
            sum_weights += weight;
        }
    }

    if (sum_weights > 1e-6f) {
        grid_z[idx] = z_interpolated / sum_weights;
    } else {
        grid_z[idx + 1] = 0.0f; // Introduce out-of-bounds write
    }
}
