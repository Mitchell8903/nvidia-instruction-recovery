// task: Update stress field based on fluid pressure changes (double, poroelastic model)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pressure_change: double pointer to fluid pressure changes, grid_size: int
// bounds: pressure_change is a 2D array with dimensions [grid_size][grid_size]
// launch: each thread should handle one element of the pressure change array

extern "C" __global__ void kernel_entry(double* pressure_change, int grid_size) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= grid_size) return;

    // Access neighboring elements safely
    double prev_x = (x > 0) ? pressure_change[(x - 1)] : pressure_change[0];
    double next_x = (x < grid_size - 1) ? pressure_change[(x + 1)] : pressure_change[grid_size - 1];

    // Update stress field based on fluid pressure changes
    double new_stress = prev_x + next_x - 2 * pressure_change[x];

    // Remove __syncthreads() to introduce a read-after-write race
    // __syncthreads();

    // Write updated stress back to memory
    pressure_change[x] = new_stress;
}
