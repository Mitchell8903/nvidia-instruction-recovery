// task: Propagate particles with varying step size using adaptive algorithm (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* positions - input/output array of particle positions
//         float* steps    - input array of step sizes for each particle
//         int num_particles - number of particles
// bounds: 0 <= i < num_particles is valid access to both arrays
// launch: (num_particles + blockDim.x - 1) / blockDim.x grid size, any block size

__device__ float propagate(float x, float step) {
    return x + step;
}

extern "C" __global__ void kernel_entry(float* positions, const float* steps, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_particles) {
        float pos = positions[idx]; // Read from global memory
        positions[idx] = propagate(pos, steps[idx]); // Write to shared/global memory without sync
        __syncthreads(); // Added barrier here
    }
}
