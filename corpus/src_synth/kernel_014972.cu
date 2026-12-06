// task: Propagate particles through a non-uniform magnetic field (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   particles: array of particle positions and velocities
// bounds: particles must be allocated and initialized with valid float values
// launch: grid-stride loop over particles, 1 block per thread, no shared memory

extern "C" __global__ void kernel_entry(float* particles, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    // Unpack particle position and velocity
    float pos_x = particles[idx * 4];
    float pos_y = particles[idx * 4 + 1];
    float vel_x = particles[idx * 4 + 2];
    float vel_y = particles[idx * 4 + 3];

    // Assume magnetic field is uniform in the x-direction
    float b_x = 0.1f;

    // Update particle velocity due to magnetic force (in y-direction)
    if (threadIdx.x % 2 == 0) {  // Example condition causing barrier divergence
        vel_y += b_x * pos_x;
    }
    __syncthreads();  // Barrier divergence here

    // Pack updated velocity back into array
    particles[idx * 4 + 2] = vel_x;
    particles[idx * 4 + 3] = vel_y;
}
