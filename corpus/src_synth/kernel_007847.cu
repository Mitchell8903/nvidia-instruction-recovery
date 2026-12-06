// task: Apply a particle-wise varying time step in integration (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* positions - output position array
//         float* velocities - input velocity array
//         const int n_particles - number of particles
// bounds: n_particles > 0
// launch: gridDim.x * blockDim.x >= n_particles

extern "C" __global__ void kernel_entry(float* positions, float* velocities, const int n_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_particles) {
        positions[idx] += velocities[idx]; // Race here
        __syncthreads();
    }
}
