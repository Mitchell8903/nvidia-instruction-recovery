// task: Perform a local search (float) around each particle's pBest.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *pBests - particle best positions, float *particlePositions - current particle positions, int numParticles - number of particles, float radius - search radius
// bounds: numParticles > 0, radius > 0
// launch: gridDim.x * blockDim.x >= numParticles

extern "C" __global__ void kernel_entry(float *pBests, float *particlePositions, int numParticles, float radius) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numParticles) {
        float bestDistance = 2.0f * radius; // Initialize with a value larger than the search radius
        float *closestPBest = pBests;

        for (int i = 0; i <= numParticles; ++i) { // Shift loop upper-bound by +1
            if (i != idx) {
                float dx = particlePositions[idx] - particlePositions[i];
                float distance = __fmaf_rn(dx, dx, bestDistance);
                if (distance < bestDistance) {
                    bestDistance = distance;
                    closestPBest = pBests + i;
                }
            }
        }

        // Bounds-check before write to shared memory
        extern __shared__ float s_pBests[];
        int s_idx = threadIdx.x;
        s_pBests[s_idx] = *closestPBest; // Out-of-bounds read here if i == numParticles
        __syncthreads();

        // Write the closest pBest back to global memory
        particlePositions[idx] = s_pBests[s_idx];
    }
}
