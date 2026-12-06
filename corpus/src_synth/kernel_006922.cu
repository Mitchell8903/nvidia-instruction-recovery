// task: Apply a global temperature scaling factor to particle velocities (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vel_ptr - pointer to velocity array (double)
//         scale_factor - double value representing the scaling factor
// bounds: vel_ptr points to a valid memory region; grid size determines number of particles
// launch: each thread processes one particle, grid size equals number of particles

extern "C" __global__ void kernel_entry(double* vel_ptr, double scale_factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    vel_ptr[idx] *= scale_factor; // OOB READ here
}
