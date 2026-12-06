// task: Identify `int` bound particles in a halo structure.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   int* particle_data: pointer to array of particle data (int values)
// bounds: each thread processes one particle, assuming grid size equals or exceeds number of particles
// launch: grid size equals or exceeds number of particles

__device__ int is_bound(int p) {
    // Placeholder for actual bound checking logic
    return p > 0;
}

extern "C" __global__ void kernel_entry(int* particle_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    int p = particle_data[idx];
    if (is_bound(p)) {
        // Mark as bound
        particle_data[idx] = -p;
    }

    // Introduce out-of-bounds read
    int oob_value = particle_data[idx + 1]; // Shift index by +1
}
