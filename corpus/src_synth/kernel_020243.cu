// task: Perform Gaussian smearing of point charges onto a grid (float, convolution with Gaussian kernel)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   charge_data - float pointer to input charge data (charge, x, y, z)
// bounds: charge_count must be a multiple of blockDim.x; grid size should match block count for full coverage
// launch: 1D grid with number of blocks equal to charge_count / blockDim.x; 1D block

__device__ float gaussian(float x) {
    return exp(-0.5f * x * x);
}

extern "C" __global__ void kernel_entry(const float* charge_data, float* output_grid, int charge_count, float sigma, int grid_size) {
    int global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index >= charge_count) return;

    float charge = charge_data[4 * global_index];
    float x = charge_data[4 * global_index + 1];
    float y = charge_data[4 * global_index + 2];
    float z = charge_data[4 * global_index + 3];

    float gaussian_kernel = gaussian(sigma);
    int output_x = (int)x;
    int output_y = (int)y;
    int output_z = (int)z;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                int nx = output_x + i;
                int ny = output_y + j;
                int nz = output_z + k;

                if (nx >= 0 && nx < grid_size && ny >= 0 && ny < grid_size && nz >= 0 && nz < grid_size) {
                    output_grid[nx * grid_size * grid_size + ny * grid_size + nz] += charge * gaussian_kernel;
                }
            }
        }
    }

    if (threadIdx.x == 0) { __syncthreads(); } // Injected barrier divergence
}
