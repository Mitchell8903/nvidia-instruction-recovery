// task: Apply periodic boundary conditions (float) to velocity components.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   vel_x: input/output array of x-velocity components
//         vel_y: input/output array of y-velocity components
//         vel_z: input/output array of z-velocity components
//         grid_size: size of the velocity arrays (1D)
// bounds:   0 <= i < grid_size for all indices i
// launch:   1D block, 1D grid; grid_size divisible by blockDim.x

extern "C" __global__ void kernel_entry(float* vel_x, float* vel_y, float* vel_z, int grid_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < grid_size) {
        // Removed __syncthreads() to create a WAR race
        vel_x[idx] = fmod(vel_x[idx], 1.0f);
        vel_y[idx] = fmod(vel_y[idx], 1.0f);
        vel_z[idx] = fmod(vel_z[idx], 1.0f);
    }
}
