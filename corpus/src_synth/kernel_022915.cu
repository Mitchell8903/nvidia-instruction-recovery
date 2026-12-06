// task: Update particle positions (float) with a non-linear velocity update.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles - pointer to float array of particle positions
// bounds: grid.x * grid.y * blockDim.x <= number of particles
// launch: 1D launch, where each thread updates one particle

__device__ void update_velocity(float* vel, float dt) {
    // Non-linear velocity update (example: simple quadratic increase)
    *vel += dt * (*vel);
}

extern "C" __global__ void kernel_entry(float* particles, float* velocities, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        // Update velocity first
        update_velocity(&velocities[idx], dt);
        
        // Then update position
        __shared__ float s_vel[256];
        s_vel[threadIdx.x] = velocities[idx];
        __syncthreads();
        
        particles[idx + 1] += dt * s_vel[threadIdx.x];  // Out-of-bounds write here
    }
}
