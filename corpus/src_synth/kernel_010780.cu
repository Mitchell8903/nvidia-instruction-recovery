// task: Calculate mean of payoffs (double, vector reduction)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* payoffs, double* mean, int N) {
    // bounds: N >= 1
    // launch: (N + blockDim.x - 1) / blockDim.x

    __shared__ double sharedSum;
    if (threadIdx.x == 0) {
        sharedSum = 0.0;
    }
    __syncthreads();

    int globalIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIndex < N) {
        atomicAdd(&sharedSum, payoffs[globalIndex]);
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedSum += __shfl_down_sync(0xFFFFFFFF, sharedSum, s);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(mean, sharedSum);
    }
}
