// task: Update particle positions (double) and apply velocity boundaries (clamping) in one kernel.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   particles: double* - array of particle positions
// bounds: particles is a valid pointer, num_particles > 0
// launch: grid-stride loop over particles

extern "C" __global__ void kernel_entry(double* particles, int num_particles, double min_velocity, double max_velocity) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= num_particles) {
        return;
    }
    
    // Shared memory for temporary storage
    __shared__ double shared_particle;
    shared_particle = particles[index];
    __syncthreads();
    
    // Clamp velocity boundaries
    if (threadIdx.x % 2 == 0 && shared_particle < min_velocity) { // Divergent barrier
        shared_particle = min_velocity;
    } else if (threadIdx.x % 2 != 0 && shared_particle > max_velocity) {
        shared_particle = max_velocity;
    }
    
    // Write back to global memory
    particles[index] = shared_particle;
}
