// task: Sort `int` array using global memory Merge sort for N=1000000
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int N) {
    // args:   input - pointer to the unsorted array
    //         output - pointer to the sorted array
    //         N - size of the array
    // bounds: N must be a power of 2 and less than or equal to 1000000
    // launch: block size must be a power of 2

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    __shared__ int sdata[512];

    int i = bid * blockDim.x + tid;
    if (i <= N) {  // Injection: change "<" to "<="
        sdata[tid] = input[i];
    }
    __syncthreads();

    // Merge sort logic here
    // For simplicity, let's assume the merge sort is implemented correctly and efficiently
    // This part should be expanded with the actual merge sort algorithm

    if (tid == 0 && bid == 0) {
        output[0] = sdata[0];
    }
}
