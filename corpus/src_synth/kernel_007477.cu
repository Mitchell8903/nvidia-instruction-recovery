// task: Sort particles by Morton code using global memory (ulong Morton codes)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_particles: pointer to array of ulong Morton codes, num_particles: number of particles
// bounds: num_particles > 0
// launch: gridDim.x * blockDim.x >= num_particles

extern "C" __global__ void kernel_entry(ulong* input_particles, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    ulong key = input_particles[idx];
    int dest_idx = idx;

    for (int stride = 1; stride < num_particles; stride *= 2) {
        __syncthreads();
        int offset = blockIdx.x * blockDim.x + threadIdx.x - stride;
        if (offset >= 0 && ((dest_idx & (stride * 2 - 1)) == dest_idx)) {
            ulong other_key = input_particles[offset];
            if (key > other_key) {
                key = other_key;
                dest_idx = offset;
            }
        }
    }

    __syncthreads();
    input_particles[dest_idx + 1] = key; // Out-of-bounds write
}
