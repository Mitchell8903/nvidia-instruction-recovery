// task: Update pBest position (half) and fitness, ensuring no data races with `__syncthreads`.
// injection_type: safe

#include <cuda_runtime.h>

// args:   pBestPos - float pointer to best position, pBestFit - float pointer to best fitness, pos - float pointer to current positions, fit - float pointer to current fitness, idx - int index of current thread, numParticles - int total number of particles
// bounds: 0 <= idx < numParticles, pBestPos and pBestFit are allocated with at least numParticles elements, pos and fit are allocated with at least numParticles * dimensions elements (dimensions = 3 in this case)
// launch: Grid size: (numParticles + blockDim.x - 1) / blockDim.x, Block size: any

__device__ void update_pBest(float* pBestPos, float* pBestFit, const float* pos, const float* fit, int idx) {
    if (fit[idx] > pBestFit[idx]) {
        atomicExch(&pBestFit[idx], fit[idx]);
        for (int i = 0; i < 3; ++i) { // Assuming 3 dimensions
            atomicExch(&pBestPos[3 * idx + i], pos[3 * idx + i]);
        }
    }
}

extern "C" __global__ void kernel_entry(float* pBestPos, float* pBestFit, const float* pos, const float* fit, int numParticles) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < numParticles) {
        update_pBest(pBestPos, pBestFit, pos, fit, idx);
    }
}
