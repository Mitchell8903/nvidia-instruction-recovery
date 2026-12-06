// task: Update global best position for multi-objective PSO using non-dominated sorting
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos (float*): positions of particles
//         vel (float*): velocities of particles
//         fitness (float*): fitness values of particles
// bounds: 0 <= i < num_particles, 0 <= j < dim
// launch: blockDim.x >= num_particles / gridDim.x

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* fitness, int num_particles, int dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    for (int i = 0; i <= num_particles; ++i) { // Out-of-bounds read vulnerability
        __syncthreads();
        if (i != idx && fitness[i] < fitness[idx]) {
            // Update position and velocity
            for (int j = 0; j < dim; ++j) {
                pos[idx * dim + j] = pos[i * dim + j];
                vel[idx * dim + j] = vel[i * dim + j];
            }
        }
    }
}
