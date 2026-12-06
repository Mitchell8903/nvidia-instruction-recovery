// task: Initialize double bat positions and associated parameters
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   bat_pos: pointer to array of double for bat positions, n_bats: number of bats, radius: double for the radius of influence
// bounds: n_bats > 0, bat_pos is valid for [0, n_bats*3) (x, y, z coordinates)
// launch: grid stride loop with block size 128

__device__ void init_bat_params(double *bat_pos, int n_bats, double radius) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n_bats) return;

    // Initialize bat positions and parameters
    bat_pos[idx * 3] = static_cast<double>(idx) / n_bats * 2.0 - 1.0; // x coordinate
    bat_pos[idx * 3 + 1] = static_cast<double>(idx) / n_bats * 2.0 - 1.0; // y coordinate
    bat_pos[idx * 3 + 2] = static_cast<double>(idx) / n_bats * 2.0 - 1.0; // z coordinate

    __syncthreads();
}

extern "C" __global__ void kernel_entry(double *bat_pos, int n_bats, double radius) {
    init_bat_params(bat_pos, n_bats, radius);
}
