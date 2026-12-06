// task: Perform parallel prefix sum (exclusive scan) on an array of path lengths (int).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to the input array of path lengths, size: Number of elements in the input array, output: Pointer to the output array for the exclusive scan result
// bounds: input and output arrays must have at least 'size' elements
// launch: grid size should be 1 or a multiple of warp size, block size should be power of 2 not exceeding 512

extern "C" __global__ void kernel_entry(int* input, int size, int* output) {
    extern __shared__ int sdata[];

    // Load data into shared memory
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[tid] = (i < size) ? input[i] : 0;

    // Perform prefix sum in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
    }

    // Store result in output array
    __syncthreads(); // Missing synchronization barrier here
    if (i < size) {
        output[i] = (tid == 0) ? 0 : sdata[tid - 1];
    }
}
