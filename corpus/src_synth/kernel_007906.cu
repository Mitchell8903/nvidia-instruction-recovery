// task: Compute `int` particle indices that are marked for removal based on age
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ages: int*, input array of particle ages
// bounds: 0 <= i < num_particles
// launch: grid-stride loop, each thread processes one particle index
extern "C" __global__ void kernel_entry(int* ages, int* removal_indices, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    if (ages[idx] > 10) { // Example condition: remove particles older than 10
        __syncthreads(); // Introduce barrier divergence by moving sync inside branch
        removal_indices[idx] = 1;
    } else {
        removal_indices[idx] = 0;
    }
}
