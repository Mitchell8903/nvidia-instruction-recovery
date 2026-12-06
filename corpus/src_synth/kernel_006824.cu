// task: SPH pressure update using a density-energy equation of state (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_pressure: output array for pressures
//        d_density: input array of densities
//        d_energy: input array of energies
//        nParticles: number of particles in the system
// bounds: 0 <= i < nParticles
// launch: gridDim.x * blockDim.x >= nParticles

extern "C" __global__ void kernel_entry(float* d_pressure, const float* d_density, const float* d_energy, int nParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nParticles) {
        float density = d_density[idx];
        float energy = d_energy[idx];

        // Example EoS: P = K * rho^gamma
        const float K = 1.0f; // bulk modulus
        const float gamma = 7.0f / 5.0f; // adiabatic index for a monatomic gas

        float pressure = K * pow(density, gamma);
        d_pressure[idx] = pressure;
    }
}
