// task: Calculate pressure force using shared memory for neighbor particle data (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles: pointer to array of float positions and velocities; stride: bytes between elements; n_particles: number of particles
// bounds: 0 <= i < n_particles for all accesses
// launch: grid-stride loop with shared memory for neighbor data

__device__ void calculate_pressure_force(float* particles, int stride, int n_particles) {
    __shared__ float shared_positions[256];
    __shared__ float shared_velocities[256];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n_particles) {
        shared_positions[threadIdx.x] = particles[idx * stride];
        shared_velocities[threadIdx.x] = particles[idx * stride + 1];
    }

    __syncthreads();

    float pressure_force = 0.0f;
    for (int j = threadIdx.x; j < n_particles; j += blockDim.x) {
        if (j != idx) {
            float dx = shared_positions[j % blockDim.x] - shared_positions[threadIdx.x];
            float dy = shared_velocities[j % blockDim.x] - shared_velocities[threadIdx.x];
            float distance_squared = dx * dx + dy * dy;
            if (distance_squared > 0.0f) {
                pressure_force += 1.0f / distance_squared;
            }
        }
    }

    particles[idx * stride] += pressure_force * shared_velocities[threadIdx.x];
}

extern "C" __global__ void kernel_entry(float* particles, int stride, int n_particles) {
    calculate_pressure_force(particles, stride, n_particles);
}
