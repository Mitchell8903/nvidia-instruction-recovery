// task: Update double particle velocity using shared memory for gBest
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int numParticles, int dim, float* gBest, float* particleVelocities) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    __shared__ float s_gBest[1024];
    int sharedIdx = threadIdx.x % 32;
    if (threadIdx.x < dim) {
        s_gBest[threadIdx.x] = gBest[idx * dim + threadIdx.x]; // OOB READ here
    }
    __syncthreads();

    for (int i = 32; i < dim; i *= 2) {
        if (sharedIdx < i && sharedIdx + i < dim) {
            s_gBest[sharedIdx] += s_gBest[sharedIdx + i];
        }
        __syncthreads();
    }

    if (sharedIdx == 0) {
        float best = s_gBest[0];
        for (int i = 1; i < dim; ++i) {
            if (s_gBest[i] > best) {
                best = s_gBest[i];
            }
        }
        gBest[idx * dim + threadIdx.x] = best;
    }

    __syncthreads();

    float currentBest = gBest[idx * dim + threadIdx.x];
    for (int i = 0; i < dim; ++i) {
        particleVelocities[idx * dim + i] += currentBest - particleVelocities[idx * dim + i];
    }
}
