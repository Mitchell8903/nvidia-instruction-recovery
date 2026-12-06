// task: Initialize gBest fitness (float) by copying the first particle's pBest fitness.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* gBest - global best fitness array, float* pBest - particle best fitness array, int nParticles - number of particles
// bounds: nParticles > 0
// launch: (1, 1, 1) with no shared memory

extern "C" __global__ void kernel_entry(float* gBest, float* pBest, int nParticles)
{
    int particleIdx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadIdx.x < nParticles)
    {
        gBest[0] = pBest[particleIdx];
    }
}
