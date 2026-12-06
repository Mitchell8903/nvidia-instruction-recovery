// task: Perform Monte Carlo swap move for different particle types (int, check energy change)
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: pointer to array of particles (type int)
// bounds: particles is at least gridDim.x * blockDim.x elements long
// launch: gridDim and blockDim must be equal

__device__ float calculate_energy_change(int new_particle, int old_particle) {
    // Example energy change calculation
    return abs(new_particle - old_particle);
}

extern "C" __global__ void kernel_entry(int* particles, int* temp_particles, int* energy_changes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    int old_particle = particles[idx];
    int new_particle = temp_particles[idx];

    float energy_change = calculate_energy_change(new_particle, old_particle);

    // Store the energy change for further processing
    energy_changes[idx] = static_cast<int>(energy_change);
}
