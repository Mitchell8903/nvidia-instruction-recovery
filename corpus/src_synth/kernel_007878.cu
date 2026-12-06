// task: Update particle velocities applying a warp-level velocity damping (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float dampen_velocity(float vel, float dampening_factor) {
    return vel * dampening_factor;
}

extern "C" __global__ void kernel_entry(float* velocities, float dampening_factor, int num_particles) {
    long long particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (particle_id >= num_particles) {
        return;
    }
    
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    
    velocities[particle_id] = dampen_velocity(velocities[particle_id], dampening_factor);
}
