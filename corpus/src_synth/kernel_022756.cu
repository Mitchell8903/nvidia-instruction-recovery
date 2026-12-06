// task: Initialize particle positions (double) for a specific sub-region of the search space.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   particles: output array to store initialized positions
// bounds: 0 <= idx < num_particles, 0 <= dim < D
// launch: gridDim.x * blockDim.x >= num_particles, blockDim.y == 1, blockDim.z == 1

__device__ void init_particle(double* particles, int idx, int dim) {
    const int D = 3; // Number of dimensions
    if (idx >= 0 && idx < gridDim.x * blockDim.x) {
        double pos = static_cast<double>(idx + dim) / (gridDim.x * blockDim.x);
        particles[idx * D + dim] = pos;
    }
}

extern "C" __global__ void kernel_entry(double* particles, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int dim = 0; dim < 3; ++dim) {
        if (threadIdx.x % 2 == 0) { // Divergent branch
            __syncthreads();
        }
        init_particle(particles, idx, dim);
    }
}
