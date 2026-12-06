// task: Update pBest positions (float) for MOPSO based on Pareto dominance.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pBest, float* pBestVel, float* particlePos, int numParticles, int numDims) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    for (int i = 0; i < numParticles; ++i) {
        if (i == idx) continue;

        bool dominates = true;
        bool dominated = false;

        for (int d = 0; d < numDims; ++d) {
            if (particlePos[i * numDims + d] > particlePos[idx * numDims + d]) {
                dominates = false;
            }
            if (particlePos[i * numDims + d] < particlePos[idx * numDims + d]) {
                dominated = true;
            }
        }

        if (dominates) {
            if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
            pBest[idx] = particlePos[i];
            pBestVel[idx] = particlePos[i] - particlePos[idx];
            if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        } else if (dominated) {
            return; // Early exit for dominated particles
        }
    }
}
