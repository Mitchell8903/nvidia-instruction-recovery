// task: Initialize gBest position (double) and gBest fitness (double) from first particle's pBest, using unified memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos - particle positions (double), vel - particle velocities (double), pBestPos - personal best positions (double), pBestFit - personal best fitnesses (double), gBestPosOut - output global best position (double), gBestFitOut - output global best fitness (double)
// bounds: pos and vel arrays are of size numParticles x dim
// launch: at least one block, each thread computes gBest from the first particle's pBest

extern "C" __global__ void kernel_entry(double* pos, double* vel, double* pBestPos, double* pBestFit, double* gBestPosOut, double* gBestFitOut) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        *gBestPosOut = pBestPos[1];  // Out-of-bounds read
        *gBestFitOut = pBestFit[1];
    }
}
