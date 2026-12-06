// task: BEM 3D interpolation of surface pressures onto a grid (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   press_out - output pressure grid (float*), press_in - input pressure data (const float*), pos_in - input positions (const float*), weights_in - input weights (const float*), num_points - number of points in the dataset, grid_size - size of the output grid
// bounds: num_points > 0, grid_size > 0
// launch: one block per thread

extern "C" __global__ void kernel_entry(float* press_out, const float* press_in, const float* pos_in, const float* weights_in, int num_points, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size * grid_size * grid_size) return;

    int x = idx / (grid_size * grid_size);
    int y = (idx / grid_size) % grid_size;
    int z = idx % grid_size;

    float pressure = 0.0f;
    for (int i = 0; i < num_points; ++i) {
        float px = pos_in[i * 3];
        float py = pos_in[i * 3 + 1];
        float pz = pos_in[i * 3 + 2];

        if (px >= x && px <= x + 1 && py >= y && py <= y + 1 && pz >= z && pz <= z + 1) {
            pressure += press_in[i] * weights_in[i];
        }
    }

    // Removed __syncthreads()
    press_out[idx] = pressure;
}
