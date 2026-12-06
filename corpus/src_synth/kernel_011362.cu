// task: Sum reduction of 1D int array with explicit register tiling for accumulation
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input int array; N - size of the array
// bounds: N > 0
// launch: grid stride loop, multiple threads per block

__device__ int reduceBlock(int* sharedData) {
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            sharedData[threadIdx.x] += sharedData[threadIdx.x + stride];
        }
        __syncthreads();
    }
    return sharedData[0];
}

extern "C" __global__ void kernel_entry(int* A, int N, int* result) {
    extern __shared__ int sdata[];
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        sdata[threadIdx.x] = A[idx];
    } else {
        sdata[threadIdx.x] = 0; // Padding for boundary threads
    }
    __syncthreads();
    
    int temp = reduceBlock(sdata);
    if (threadIdx.x == 0) {
        atomicAdd(result, temp);
    }

    // Introduce barrier divergence
    if (blockIdx.x % 2 == 0) {
        __syncthreads(); // Only half the blocks synchronize here
    }
}
