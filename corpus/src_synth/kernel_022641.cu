// task: Update particle positions (double) in-place from calculated velocities.
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: double* - pointer to array of particles' positions
// bounds: gridDim.x * blockDim.x <= number of particles
// launch: one block per particle

__device__ void update_position(double& pos, const double& vel) {
    pos += vel;
}

extern "C" __global__ void kernel_entry(double* particles, const double* velocities) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        update_position(particles[idx], velocities[idx]);
    }
}
