// task: Calculate mass of a multi-particle system (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ptrParticles: pointer to an array of doubles representing particle masses
// bounds: ptrParticles is valid for at least gridDim.x * blockDim.x elements
// launch: 1D grid, 1D block

__device__ double calculateMass(const double* ptrParticles, int index) {
    return ptrParticles[index];
}

extern "C" __global__ void kernel_entry(double* result, const double* ptrParticles, int numParticles) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= numParticles) {
        return;
    }
    
    *result = calculateMass(ptrParticles, index);  // Removed __syncthreads() here
}
