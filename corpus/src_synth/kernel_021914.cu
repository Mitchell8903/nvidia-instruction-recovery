// task: Perform a parallel reduction to sum fitness values for population average (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   fFitValues - input array of fitness values (float), nPopSize - size of the population (int)
// bounds: nPopSize is a positive integer
// launch: gridDim.x * blockDim.x >= nPopSize

__device__ float reduceSum(float* arr, int idx) {
    if (idx >= 0 && idx < blockDim.x) {
        __shared__ float shared_sum[256];
        int tid = threadIdx.x;
        shared_sum[tid] = arr[idx];
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                shared_sum[tid] += shared_sum[tid + s];
            }
            __syncthreads();
        }
        return tid == 0 ? shared_sum[0] : 0;
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* fFitValues, float* fPopulationAverage, int nPopSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPopSize) {
        return;
    }
    float sum = reduceSum(fFitValues, idx);
    // Removed __syncthreads() here
    if (threadIdx.x == 0) {
        atomicAdd(fPopulationAverage, sum);
    }
}
