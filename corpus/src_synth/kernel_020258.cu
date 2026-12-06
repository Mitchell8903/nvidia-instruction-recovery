// task: Generate a random displacement for particles in grand canonical MC (float, curand)
// injection_type: raw_data_race

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   nParticles - number of particles
// bounds: nParticles > 0
// launch: gridDim.x * blockDim.x >= nParticles

__device__ float randomFloat(curandState *state) {
    return curand_uniform(state);
}

extern "C" __global__ void kernel_entry(int nParticles, curandState *states, float *displacements) {
    int particleId = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleId >= nParticles) {
        return;
    }

    curandState localState = states[particleId];
    displacements[particleId] = randomFloat(&localState);
    states[particleId] = localState;
}
