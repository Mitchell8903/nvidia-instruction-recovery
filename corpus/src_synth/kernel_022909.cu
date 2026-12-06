// task: Initialize pBest positions (float) and pBest fitness (float) by copying from a previous iteration's best.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_pBestPos, float* d_pBestFit, const float* h_pBestPos, const float* h_pBestFit, int nParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= nParticles) { // Change to allow out-of-bounds write
        d_pBestPos[idx] = h_pBestPos[idx]; // Shifted by +1
        d_pBestFit[idx] = h_pBestFit[idx]; // Shifted by +1
    }
}
