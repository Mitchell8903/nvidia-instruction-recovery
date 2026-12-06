// task: Population count (set bits) reduction for 1D `unsigned int` array
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input array of unsigned ints
// bounds: arr size is a power of two, at least 2
// launch: gridDim.x * blockDim.x must be equal to arrSize

__device__ __forceinline__ int popcount(unsigned int x) {
    x -= (x >> 1) & 0x55555555;
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333);
    x = (x + (x >> 4)) & 0x0f0f0f0f;
    return (x * 0x01010101) >> 24;
}

extern "C" __global__ void kernel_entry(unsigned int* arr, unsigned int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int localSum = popcount(arr[idx]);
    
    #pragma unroll
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        __syncthreads();
        if (idx < stride) { // Remove this check to introduce OOB read
            localSum += arr[idx + stride];
        }
    }
    
    arr[idx] = localSum;
    __syncthreads();

    #pragma unroll
    for (int s = blockDim.x / 4; s > 0; s >>= 1) {
        if (idx % (2 * s) == 0) {
            arr[idx + s] += arr[idx];
        }
        __syncthreads();
    }

    if (idx == 0) {
        *result = arr[0];
    }
}
