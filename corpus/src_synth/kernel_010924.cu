// task: Aggregate risk factors (double, sum by category, atomic)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* riskFactors, int* categories, double* results, int numFactors) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numFactors) return;

    int category = categories[idx];
    double factor = riskFactors[idx];

    extern __shared__ double sharedSum[];
    int tid = threadIdx.x;
    int sidx = tid * 2;

    sharedSum[sidx] = 0.0;
    sharedSum[sidx + 1] = factor; // Missing __syncthreads() here
    // __syncthreads(); // Uncommenting this would fix the race

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedSum[sidx] += sharedSum[sidx + s * 2];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&results[category], sharedSum[sidx]);
    }
}
