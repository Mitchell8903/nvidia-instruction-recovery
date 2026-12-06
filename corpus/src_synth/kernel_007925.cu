// task: Compute `int` particle IDs of particles entering a predefined region of interest
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   particles: pointer to array of int particle positions; bounds: [0, num_particles)
//         radius: int radius of the region of interest; bounds: > 0
//         center: int coordinates of the center of the region of interest; bounds: [-radius, radius]
//         num_particles: number of particles; bounds: > 0
// launch: grid-stride loop over particles; block size must be power of two <= 512

extern "C" __global__ void kernel_entry(int* particles, int radius, int center, int* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bs = blockDim.x;
    const long long num_particles = gridDim.x * blockDim.x;

    __shared__ int shared_buffer[512];

    for (long long i = tid + bid * bs; i < num_particles; i += bs) {
        if (i >= num_particles) return;

        int particle_pos = particles[i];
        int distance = abs(particle_pos - center);

        if (distance <= radius) {
            shared_buffer[tid] = i;
        } else {
            shared_buffer[tid] = -1;
        }

        __syncthreads();

        if (tid == 0) {
            for (int j = 0; j < bs; ++j) {
                if (shared_buffer[j] != -1) {
                    output[shared_buffer[j]] = i;
                }
            }
        }

        // Introduce barrier divergence
        if (tid < 256) { __syncthreads(); } // Change this line to introduce divergence

        __syncthreads();
    }
}
