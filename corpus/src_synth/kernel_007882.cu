// task: Integrate particle internal energy using thermal conduction and pressure work terms (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* particles: input/output array of particle energies, [num_particles]
// bounds: num_particles > 0
// launch: grid-stride loop with dynamic shared memory allocation per block

__device__ float calculate_conduction(float* particles, int idx, int num_particles) {
    float energy = particles[idx];
    if (idx > 0) {
        energy -= particles[idx - 1];
    }
    if (idx < num_particles - 1) {
        energy -= particles[idx + 1];
    }
    return energy;
}

__device__ float calculate_pressure_work(float particle, float pressure) {
    return particle * pressure;
}

extern "C" __global__ void kernel_entry(float* particles, float* energies, int num_particles, float thermal_conduction_coeff, float pressure) {
    extern __shared__ float shared_memory[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_particles) return;

    float local_energy = calculate_conduction(particles, idx, num_particles);
    local_energy += calculate_pressure_work(particles[idx], pressure);

    shared_memory[threadIdx.x] = local_energy;
    // Removed __syncthreads()

    int s_idx = threadIdx.x;
    while (s_idx < blockDim.x) {
        if (idx + s_idx > 0) {
            shared_memory[s_idx] -= shared_memory[s_idx - 1];
        }
        s_idx += blockDim.x;
    }

    if (threadIdx.x == 0) {
        energies[idx] = shared_memory[blockDim.x - 1];
    }
}
