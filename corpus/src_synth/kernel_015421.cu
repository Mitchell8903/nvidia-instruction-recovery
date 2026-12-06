// task: Compute `double` heating/cooling functions for plasma.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   nParticles: number of particles in the simulation
// bounds: nParticles > 0
// launch: grid-stride loop with block size divisible by nParticles
extern "C" __global__ void kernel_entry(int nParticles, double *positions, double *temperatures, double *heatRates)
{
    int particleIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleIdx >= nParticles) return;

    // Example heating function: proportional to temperature
    double heatRate = temperatures[particleIdx] / 10.0;
    heatRates[particleIdx] = heatRate; // Non-atomic write

    // Example cooling function: exponential decay based on position
    double distanceFromOrigin = sqrt(positions[particleIdx * 2] * positions[particleIdx * 2] + 
                                    positions[particleIdx * 2 + 1] * positions[particleIdx * 2 + 1]);
    double coolingRate = exp(-distanceFromOrigin / 50.0);
    heatRates[particleIdx] -= coolingRate; // Non-atomic write
}
