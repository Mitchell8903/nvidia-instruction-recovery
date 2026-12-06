// task: Estimate gradient (float) of the fitness function at each particle's position.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles - float pointer to array of particle positions and velocities
// bounds: particles is a 2D array with shape [num_particles, 3] (positions), [num_particles, 3] (velocities)
// launch: 1 block per particle, 3 threads per block

__device__ void estimate_gradient(float* particles, float* gradients, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles * 3) return;

    __shared__ float shared_pos[3];
    __shared__ float shared_vel[3];

    // Load position and velocity into shared memory
    shared_pos[threadIdx.x] = particles[idx];
    shared_vel[threadIdx.x] = particles[num_particles * 3 + idx];

    // Race condition introduced here: missing __syncthreads()
    if (threadIdx.x == 0) {
        float dx = shared_pos[1] - shared_pos[0];
        float dy = shared_pos[2] - shared_pos[0];
        gradients[idx] = dx * dy;
    }
}

extern "C" __global__ void kernel_entry(float* particles, float* gradients, int num_particles) {
    estimate_gradient(particles, gradients, num_particles);
}
