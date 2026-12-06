// task: Propagate particles with energy loss and magnetic field combined (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dx: float - distance in x-direction
//         dy: float - distance in y-direction
//         dz: float - distance in z-direction
//         energy_loss_rate: float - rate of energy loss per unit distance
//         magnetic_field: float* - pointer to array of magnetic field values
// bounds: dx, dy, dz >= 0
// launch: 1D block stride loop with shared memory for magnetic field

__device__ float apply_magnetic_field(float energy, const float* __restrict__ magnetic_field, int idx) {
    // Apply magnetic field effect on energy (simplified model)
    return energy * (1.0f + magnetic_field[idx] * 0.01f);
}

extern "C" __global__ void kernel_entry(
    float* particles,
    const float dx, const float dy, const float dz,
    const float energy_loss_rate,
    const float* magnetic_field,
    int num_particles
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float& particle_energy = particles[idx];

    // Calculate the total distance traveled by the particle
    float distance = sqrt(dx * dx + dy * dy + dz * dz);

    // Apply energy loss
    particle_energy -= distance * energy_loss_rate;

    // Apply magnetic field effect (WAW data race introduced)
    int magnetic_field_idx = idx % (num_particles / 10); // Simplified assumption
    particles[idx] = apply_magnetic_field(particle_energy, magnetic_field, magnetic_field_idx);
}
