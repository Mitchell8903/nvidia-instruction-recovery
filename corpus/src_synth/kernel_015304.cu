// task: Perform `long long` atomic add on a global sum.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* values, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared_sum;
    if (threadIdx.x == 0) shared_sum = 0.0f;
    __syncthreads();

    atomicAdd(&shared_sum, values[idx]);
    
    if (threadIdx.x < blockDim.x / 2) { // Introduce barrier divergence
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(values + n, shared_sum);
    }
}
