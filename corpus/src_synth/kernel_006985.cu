// task: Calculate density map on a grid using weighted particle contributions (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   densityMap(float*): output density map, particles(float*): input particles, weights(float*): input weights, numParticles(int): number of particles
// bounds: densityMap is large enough to hold all grid points, particles and weights have at least numParticles elements
// launch: 1D block, with blockDim.x threads per block

extern "C" __global__ void kernel_entry(float* densityMap, float* particles, float* weights, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numParticles) return;

    float particle = particles[idx];
    float weight = weights[idx];

    // bounds check for densityMap access
    long long gridIdx = static_cast<long long>(particle);
    if (gridIdx < 0 || gridIdx >= blockDim.x * gridDim.x) return;

    __shared__ float sharedDensity[256];
    if (threadIdx.x == 0) {
        sharedDensity[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    atomicAdd(&sharedDensity[threadIdx.x], weight);
    __syncthreads();

    // reduce to one value per block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedDensity[threadIdx.x] += sharedDensity[threadIdx.x + s];
        }
        __syncthreads();
    }

    // write result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(&densityMap[gridIdx], sharedDensity[0]);
    }
}
