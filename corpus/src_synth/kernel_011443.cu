// task: Exclusive prefix sum of 1D int array
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    __shared__ int shared[256];
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data into shared memory
    if (idx < n) {
        shared[threadIdx.x] = input[idx];
    } else {
        shared[threadIdx.x] = 0;  // Initialize to zero for out-of-bounds elements
    }
    __syncthreads();
    
    // Compute prefix sum in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }
    
    // Introduce barrier divergence
    int tid = threadIdx.x;
    if (tid % 2 == 0) {  // Conditional sync
        __syncthreads();
    }
    
    // Write result to output array
    if (idx < n) {
        output[idx] = shared[threadIdx.x];
    }
}
