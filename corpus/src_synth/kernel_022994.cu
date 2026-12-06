// task: Update pBest position (double) and fitness using `__shfl_xor_sync` for warp-wide comparison.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pBestPos: pointer to best position array, pFitness: pointer to fitness array, pos: individual's position, fitness: individual's fitness
// bounds: pBestPos and pFitness are aligned by warp size; all threads in a warp have unique positions and fitnesses
// launch: One thread per element in the population

extern "C" __global__ void kernel_entry(double* pBestPos, double* pFitness, const double* pos, const double* fitness) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warpId = tid / 32;
    int laneId = tid & 0x1f;

    __shared__ double sharedPos[32];
    __shared__ double sharedFitness[32];

    sharedPos[laneId] = pos[tid];
    sharedFitness[laneId] = fitness[tid];
    __syncthreads();

    for (int offset = 16; offset > 0; offset >>= 1) {
        sharedFitness[laneId] = fmax(sharedFitness[laneId], __shfl_xor_sync(0xffffffff, sharedFitness[laneId], offset));
        if (sharedFitness[laneId] == sharedFitness[tid ^ offset]) {
            sharedPos[laneId] = pos[tid ^ offset];
        }
    }

    // Introduce barrier divergence
    if (laneId < 16) { __syncthreads(); } // Only the first half of the warp waits at the barrier

    if (laneId == 0) {
        pBestPos[warpId] = sharedPos[0];
        pFitness[warpId] = sharedFitness[0];
    }
}
