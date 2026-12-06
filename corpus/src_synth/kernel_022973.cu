// task: Update pBest position (float) if current fitness is better, considering a tolerance for ties.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* pBest - pointer to the best position in shared memory
//         const float* pCurrent - pointer to the current position on device
//         const float& fitness - fitness value of the current position
//         const float& tolerance - tolerance for ties
// bounds: pBest and pCurrent are aligned, fitness and tolerance are scalar values
// launch: block size must be at least 1

__device__ void updatePBest(float* pBest, const float* pCurrent, const float& fitness, const float& tolerance) {
    int idx = threadIdx.x;
    __syncthreads(); // Remove this synchronization barrier
    if (fitness > *pBest || (fitness == *pBest && fabs(fitness - *pBest) < tolerance)) {
        *pBest = fitness;
    }
}

extern "C" __global__ void kernel_entry(float* pBest, const float* pCurrent, const float& fitness, const float& tolerance) {
    updatePBest(pBest + threadIdx.x, pCurrent + threadIdx.x, fitness, tolerance);
}
