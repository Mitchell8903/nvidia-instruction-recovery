// task: MD compute temperature from average kinetic energy (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculateTemperature(float *kinetic_energies, int numParticles) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < numParticles; i += blockDim.x) {
        sum += kinetic_energies[i];
    }
    __syncthreads();
    
    if (threadIdx.x == 0) {
        float totalSum = 0.0f;
        for (int i = 0; i <= blockDim.x; ++i) { // Out-of-bounds write here
            totalSum += __shfl_sync(0xFFFFFFFF, sum, i);
        }
        return totalSum / numParticles;
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float *kinetic_energies, float *temperature, int numParticles) {
    *temperature = calculateTemperature(kinetic_energies, numParticles);
}
