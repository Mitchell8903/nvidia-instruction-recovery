// task: Reduce gBest position (double) using `__shfl_xor_sync` for block-level reduction and then atomic.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   gBestPos: pointer to global best position array, nParticles: number of particles
// bounds: nParticles is a positive integer
// launch: 1 block, at least nParticles threads

extern "C" __global__ void kernel_entry(double *gBestPos, int nParticles) {
    extern __shared__ double sBestPos[];

    int tid = threadIdx.x;
    long long idx = tid;

    // Load particle positions into shared memory
    if (idx < nParticles) {
        sBestPos[tid] = gBestPos[idx];
    } else {
        sBestPos[tid] = 0.0; // Initialize unused elements to avoid race conditions
    }
    __syncthreads();

    // Block-level reduction using __shfl_xor_sync
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            sBestPos[tid] += sBestPos[tid + stride];
        }
        __syncthreads();
    }

    // Write the result to global memory without atomicAdd
    gBestPos[0] = sBestPos[0]; // Vulnerable write-after-write race condition
}
