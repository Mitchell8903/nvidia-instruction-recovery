// task: Initialize particle positions (float) in shared memory, then copy to global memory.
// injection_type: safe

#include <cuda_runtime.h>

// args:   num_particles: number of particles to initialize
// bounds: num_particles > 0
// launch: grid-stride loop over particles
extern "C" __global__ void kernel_entry(int num_particles, float* global_pos) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    __shared__ float shared_pos[256];

    // Initialize particle position in shared memory
    shared_pos[threadIdx.x] = static_cast<float>(idx);

    __syncthreads();

    // Copy from shared to global memory
    global_pos[idx * 2 + 0] = shared_pos[threadIdx.x];
    global_pos[idx * 2 + 1] = static_cast<float>(idx) * 2.0f;

    __syncthreads();
}
