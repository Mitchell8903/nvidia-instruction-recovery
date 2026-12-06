// task: Reduce gBest position (float) using cooperative groups to synchronize blocks for final reduction.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* gBest, int nParticles) {
    __shared__ float sharedBest[128];

    int tid = threadIdx.x;
    int pid = blockIdx.x;

    // Load each particle's best position into shared memory
    if (pid * blockDim.x + tid < nParticles) {
        sharedBest[tid] = gBest[pid * blockDim.x + tid];
    } else {
        sharedBest[tid] = 0.0f; // Initialize to zero for out-of-bounds threads
    }

    __syncthreads();

    // Perform a grid-stride reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedBest[tid] = fminf(sharedBest[tid], sharedBest[tid + s]);
        }
        __syncthreads();
    }

    // Write the block's best position to global memory
    if (tid == 0) {
        gBest[blockIdx.x] = sharedBest[0];
    }
}
