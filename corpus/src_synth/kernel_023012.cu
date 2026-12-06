// task: Initialize gBest position (double) and gBest fitness (double) from an array of pre-calculated bests.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos - pointer to array of positions, fit - pointer to array of fitnesses, nParticles - number of particles
// bounds: 0 <= i < nParticles
// launch: grid-stride loop over i

__device__ void setBest(double* gBestPos, double* gBestFit, const double* pos, const double* fit, int nParticles) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (long long i = tid; i < nParticles; i += gridDim.x * blockDim.x) {
        if (fit[i] > *gBestFit) {
            *gBestPos = pos[i];
        }
        *gBestFit = fit[i];  // Removed __syncthreads() here
    }
}

extern "C" __global__ void kernel_entry(double* gBestPos, double* gBestFit, const double* pos, const double* fit, int nParticles) {
    setBest(gBestPos, gBestFit, pos, fit, nParticles);
}
