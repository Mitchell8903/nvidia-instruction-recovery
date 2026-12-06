// task: PIC calculate total kinetic energy (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   mass[] - float array of particle masses
// bounds: mass[0:nParticles-1] is valid
// launch: grid stride loop, nThreads >= nParticles

__device__ __forceinline__
float calculate_kinetic_energy(float mass) {
    return 0.5f * mass * mass;
}

extern "C" __global__ void kernel_entry(float* kinetic_energies, const float* masses, int nParticles) {
    long long particleId = blockIdx.x * blockDim.x + threadIdx.x;

    if (particleId < nParticles) {
        float mass = masses[particleId];
        float energy = calculate_kinetic_energy(mass);
        kinetic_energies[particleId] = energy;
    }
}
