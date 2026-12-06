// task: Update particle positions from positions and velocities using Euler integrator (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos_ptr  - pointer to positions array (float)
//         vel_ptr  - pointer to velocities array (float)
//         dt       - time step size (float)
// bounds: n > 0, pos_ptr and vel_ptr are valid pointers to at least n elements
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* pos_ptr, float* vel_ptr, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    pos_ptr[idx] += vel_ptr[idx] * dt;  // Removed if (threadIdx.x == 0)
}
