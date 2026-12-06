// task: Compute total kinetic energy of fluid (sum over cells, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float kinetic_energy(float mass, float velocity) {
    return 0.5f * mass * velocity * velocity;
}

extern "C" __global__ void kernel_entry(const float* masses, const float* velocities, float* total_energy, int num_cells) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_cells) return;

    atomicAdd(total_energy, kinetic_energy(masses[idx], velocities[idx])); // Removed __syncthreads()
}
