// task: Update particle states using a generic proposal kernel (float)
// injection_type: waw_data_race

// args:   particles: array of particle states, dt: time step, num_particles: number of particles
// bounds: particles is a valid pointer to an array of at least num_particles elements
// launch: grid-stride loop with each thread updating one particle

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* particles, float dt, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    __shared__ float shared_buffer[256];
    float old_state = particles[idx];
    float new_state = old_state + dt; // Example update: add time step

    shared_buffer[threadIdx.x] = new_state;
    __syncthreads();

    particles[idx] = shared_buffer[0]; // Remove the if (threadIdx.x == 0) guard
}
