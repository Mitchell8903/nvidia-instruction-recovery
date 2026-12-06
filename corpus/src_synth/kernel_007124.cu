// task: Compute total system energy, including external potential, in a single kernel (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   nParticles: number of particles (int)
// bounds: nParticles > 0
// launch: gridDim.x * blockDim.x >= nParticles

extern "C" __global__ void kernel_entry(int nParticles, double* positions, double* masses, double* externalPotential, double* totalEnergy) {
    const int particleIdx = blockIdx.x * blockDim.x + threadIdx.x;

    if (particleIdx >= nParticles) {
        return;
    }

    double energy = 0.0;

    // Compute internal potential
    for (int j = 0; j < nParticles; ++j) {
        if (j != particleIdx) {
            double dx = positions[particleIdx * 3] - positions[j * 3];
            double dy = positions[particleIdx * 3 + 1] - positions[j * 3 + 1];
            double dz = positions[particleIdx * 3 + 2] - positions[j * 3 + 2];
            double rSquared = dx * dx + dy * dy + dz * dz;
            energy += masses[particleIdx] * masses[j] / sqrt(rSquared);
        }
    }

    // Add external potential
    energy += externalPotential[particleIdx];

    __shared__ double threadEnergy[1024];
    threadEnergy[threadIdx.x] = energy;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            threadEnergy[threadIdx.x] += threadEnergy[threadIdx.x + s];
        }
        // Removed __syncthreads()
    }

    if (threadIdx.x == 0) {
        atomicAdd(totalEnergy, threadEnergy[0]);
    }
}
