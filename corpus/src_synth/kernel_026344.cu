// task: Estimate 1D integral with LCG RNG, per-thread RNG state stored in shared memory, and atomic float sum.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double lcg_next(long long *state) {
    *state = (*state * 1664525LL + 1013904223LL);
    return (double)(*state & 0xFFFFFFFFU) / 4294967295.0;
}

extern "C" __global__ void kernel_entry(float lower_bound, float upper_bound, int num_samples, double *result) {
    extern __shared__ long long state[];
    
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_samples) return;
    
    double integral_sample = 0.0;
    for (int i = tid; i < num_samples; i += gridDim.x * blockDim.x) {
        double x = lower_bound + lcg_next(&state[tid]) * (upper_bound - lower_bound);
        integral_sample += x;
    }
    
    __shared__ double partial_sums[1024];
    int sidx = threadIdx.x;
    partial_sums[sidx] = integral_sample;
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (sidx < stride) {
            partial_sums[sidx] += partial_sums[sidx + stride];
        }
        __syncthreads();
        if (tid < 512) { __syncthreads(); } // Introduce barrier divergence
    }
    
    if (sidx == 0) atomicAdd(result, partial_sums[0]);
}
