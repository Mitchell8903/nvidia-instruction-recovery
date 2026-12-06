// task: Find `double` block-level minimum of an array using `cooperative groups`.
// injection_type: oob_read

// args:   arr: input array, size: number of elements in the array
// bounds: size must be a power of two for block-level reduction
// launch: gridDim.x * blockDim.x == size

#include <cuda_runtime.h>
#include <cooperative_groups.h>

__device__ double reduceBlock(double* data) {
    cooperative_groups::thread_block block = cooperative_groups::this_thread_block();
    
    // Initialize shared memory
    __shared__ double sdata[32];
    int tid = threadIdx.x;
    sdata[tid] = (tid < blockDim.x) ? data[blockIdx.x * blockDim.x + tid] : 0.0;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmin(sdata[tid], sdata[tid + s]); // Out-of-bounds read here
        }
        __syncthreads();
    }

    return sdata[0];
}

extern "C" __global__ void kernel_entry(double* arr, double* result, int size) {
    if (threadIdx.x == 0) {
        *result = reduceBlock(arr);
    }
}
