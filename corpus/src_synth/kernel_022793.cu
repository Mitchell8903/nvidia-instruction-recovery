// task: Initialize pBest positions (double) using `memcpy`-like operation for entire particle.
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos_ptr [output pointer to initialized particles], nParticles [number of particles]
// bounds: nParticles > 0, pos_ptr is valid device memory
// launch: grid stride loop, each block handles a portion of the particles

__device__ void safe_memcpy(double* dest, const double* src, int count) {
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        dest[i] = src[i];
    }
}

extern "C" __global__ void kernel_entry(double* pBest, const double* particles, int nParticles) {
    const int particleIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleIdx < nParticles) {
        safe_memcpy(&pBest[particleIdx * 3], &particles[particleIdx * 3], 3);
    }
}
