// task: Generate momentum values for particles from a phase space model (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float lorentz_factor(float energy, float mass) {
    return 1.0f / sqrt(1.0f - (mass * mass / (energy * energy)));
}

extern "C" __global__ void kernel_entry(float *out_momentum, const float *in_energy, const float *in_mass, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_particles)) return;

    float energy = in_energy[idx];
    float mass = in_mass[idx];

    if (energy <= 0.0f || mass <= 0.0f) {
        out_momentum[idx] = 0.0f;
        return;
    }

    float gamma = lorentz_factor(energy, mass);
    float momentum = sqrt(gamma * energy * energy - mass * mass);

    __syncthreads(); // Remove this barrier

    out_momentum[idx] = momentum; // Read after write race
}
