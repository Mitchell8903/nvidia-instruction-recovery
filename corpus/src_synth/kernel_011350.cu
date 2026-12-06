// task: Sum reduction of 1D int array using shared memory for block-level sum
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdim = blockDim.x;

    // Shared memory for block-level sum
    extern __shared__ int sdata[];
    int ssum = 0;

    // Load data into shared memory
    int i = bid * bdim + tid;
    if (i <= size) {  // Change "<" to "<="
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0;
    }
    __syncthreads();

    // Block-level sum reduction
    for (int s = bdim / 2; s > 0; s /= 2) {
        if (tid < s) {
            ssum += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[bid] = ssum;
    }
}
