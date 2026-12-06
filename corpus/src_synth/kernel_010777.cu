// task: Aggregate discounted payoffs (double, block-level shared memory reduction)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double reduce_block(double* shared, int tid) {
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }
    return shared[0];
}

extern "C" __global__ void kernel_entry(double* discounts, double* payoffs, double* results, int n) {
    extern __shared__ double shared[];
    
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = gridDim.x * blockDim.x;
    double local_sum = 0.0;

    for (long long i = tid; i <= n; i += stride) { // Change from < to <=
        local_sum += discounts[i] * payoffs[i]; // Shift index by +1
    }

    shared[threadIdx.x] = local_sum;
    __syncthreads();

    results[blockIdx.x] = reduce_block(shared, threadIdx.x);
}
