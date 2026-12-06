// task: Bitwise AND reduction of 1D `unsigned int` array
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr - input array to reduce
// bounds: arr is a valid pointer; size >= 1
// launch: 1 block with at least size threads

__device__ unsigned int bit_and_reduce(unsigned int *arr, long long idx) {
    if (idx < arr[0]) return arr[idx];
    return arr[0] & bit_and_reduce(arr + 1, idx - 1);
}

extern "C" __global__ void kernel_entry(unsigned int *arr, unsigned int *result) {
    __shared__ unsigned int sdata[256];

    long long tid = threadIdx.x;
    long long bid = blockIdx.x;

    // Load data into shared memory
    if (tid < arr[0]) {
        sdata[tid] = bit_and_reduce(arr + bid * blockDim.x, tid);
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] &= sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        atomicMin(result + bid, sdata[0]);
    }
}
