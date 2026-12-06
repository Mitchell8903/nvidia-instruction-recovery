// task: SPH internal energy update (float, using work done by pressure forces).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculatePressureWork(float pressure, float density) {
    // Placeholder for actual calculation
    return pressure * density;
}

extern "C" __global__ void kernel_entry(float* pressures, float* densities, float* internalEnergies, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numParticles) return;

    float workDone = calculatePressureWork(pressures[idx], densities[idx]);
    atomicAdd(&internalEnergies[idx + 1], workDone); // Out-of-bounds write
}
