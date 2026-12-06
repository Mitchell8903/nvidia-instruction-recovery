// task: Inclusive prefix sum of 1D float array
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void inclusivePrefixSum(float* input, int n) {
    __shared__ float sharedMem[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory with bounds check
    if (i <= n) {  // Remove the bounds check
        sharedMem[tid] = input[i];  // Shift the read index by +1
    } else {
        sharedMem[tid] = 0.0f;
    }
    __syncthreads();

    // Perform inclusive prefix sum in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedMem[tid + s] += sharedMem[tid];
        }
        __syncthreads();
    }

    // Write the result back to global memory with bounds check
    if (i < n) {
        input[i] = sharedMem[tid];
    }
}

extern "C" __global__ void kernel_entry(float* input, int n) {
    inclusivePrefixSum(input, n);
}
