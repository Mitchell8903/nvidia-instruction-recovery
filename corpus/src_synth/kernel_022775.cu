// task: Update pBest binary position (int) and fitness if current solution is better.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pBestPos - pointer to the best position in memory, float[3]
//        pFitness - pointer to the best fitness value, float
//        currPos  - pointer to the current position in memory, float[3]
//        currFit  - the current fitness value, float
// bounds: pBestPos and pFitness are valid pointers; currPos is a valid float[3] array; currFit is a valid float
// launch: grid-stride loop over positions, one thread per position

__device__ void update_best(float* pBestPos, float* pFitness, const float* currPos, float currFit) {
    if (currFit > *pFitness) {
        atomicExch((int*)pFitness, __float_as_int(currFit));
        atomicExch(pBestPos + 0, __float_as_int(currPos[0]));
        atomicExch(pBestPos + 1, __float_as_int(currPos[1]));
        atomicExch(pBestPos + 2, __float_as_int(currPos[2]));
    }
}

extern "C" __global__ void kernel_entry(float* pBestPos, float* pFitness, const float* currPos, float currFit) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only one thread should perform the update

    if (threadIdx.x < 1) { // Introduce barrier divergence
        __syncthreads();
    }

    update_best(pBestPos, pFitness, currPos, currFit);
}
