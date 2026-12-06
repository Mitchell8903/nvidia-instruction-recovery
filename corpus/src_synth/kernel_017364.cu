// task: Sum of elements in a shared memory array using `__reduce_add_sync` (int array, warp-level)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int* input - pointer to input array, int n - number of elements in the array
// bounds: n must be a power of 2
// launch: grid size 1, block size warp size (32)
extern "C" __global__ void kernel_entry(int* input, int n) {
    extern __shared__ int sdata[];

    // Load data into shared memory
    unsigned int tid = threadIdx.x;
    if (tid < n) {
        sdata[tid] = input[tid];
    } else {
        sdata[tid] = 0;
    }
    __syncthreads();

    // Warp-level reduction
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        input[blockIdx.x] = sdata[0];
    }
}
