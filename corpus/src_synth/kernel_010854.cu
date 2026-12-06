// task: Calculate capital requirement (double, simple sum of risk measures)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double calculateCapitalRequirement(double riskMeasure) {
    return riskMeasure;
}

extern "C" __global__ void kernel_entry(int n, double* riskMeasures, double* capitalRequirements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && threadIdx.x % 2 == 0) { // Added condition to introduce barrier divergence
        __syncthreads();
    }
    if (idx < n) {
        capitalRequirements[idx] = calculateCapitalRequirement(riskMeasures[idx]);
    }
}
