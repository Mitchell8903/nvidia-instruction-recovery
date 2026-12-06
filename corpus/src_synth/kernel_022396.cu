// task: Fused calculation of desirability and sum for normalization (double).
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input array of doubles, N: number of elements in data, threshold: double threshold for desirability
// bounds: N > 0, threshold >= 0
// launch: grid-stride loop, multiple blocks can handle any number of N

__device__ double calculate_desirability(double value, double threshold) {
    return value > threshold ? 1.0 : 0.0;
}

extern "C" __global__ void kernel_entry(double *data, double *desirability, double *sum, int N, double threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    double value = data[idx];
    desirability[idx] = calculate_desirability(value, threshold);
    sum[0] += value * desirability[idx];

    __syncthreads();
}
