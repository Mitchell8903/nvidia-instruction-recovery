// task: Calculate particle pressure in IISPH using an iterative solver (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   nParticles: number of particles, h: spacing between particles, restDensity: reference density, compressibility: material property, pressure: output array for pressures
// bounds: 0 <= i < nParticles
// launch: gridDim.x * blockDim.x >= nParticles

__device__ float calcPressure(float rho, float restDensity, float compressibility) {
    return (rho - restDensity) * compressibility;
}

extern "C" __global__ void kernel_entry(int* nParticles, float* h, float* restDensity, float* compressibility, float* pressure) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= *nParticles) return;

    float rho = __ldg(h + idx); // Assuming h is already pre-loaded to shared memory or coalesced
    float comp = __ldg(compressibility);
    pressure[idx] = calcPressure(rho, *restDensity, comp); // Removed __syncthreads()
}
