// task: Update `double` precision particle velocities with `atomic` force accumulation
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   double* vel - particle velocities
// bounds: none (assumed to be managed externally)
// launch: grid-stride loop, block size must be a multiple of warp size

__device__ void apply_force(double& vel, double force) {
    vel = force;  // Replaced atomicAdd with a plain non-atomic write
}

extern "C" __global__ void kernel_entry(double* dev_vel, const double* dev_force, long long num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    apply_force(dev_vel[idx], dev_force[idx]);  // Removed the if (threadIdx.x == 0) guard
}
