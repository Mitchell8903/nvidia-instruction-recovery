// task: Sort `unsigned int` array with a two-pass counting sort for 32-bit unsigned integers
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input array to sort, output array for sorted values
// bounds: input array size is a multiple of block size
// launch: grid stride loop over all blocks; assume no empty blocks

extern "C" __global__ void kernel_entry(unsigned int* input, unsigned int* output, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = bid * blockDim.x + tid;

    // Initialize shared memory
    __shared__ int count[256];

    // Clear shared memory
    if (tid < 256) {
        count[tid] = 0;
    }
    __syncthreads();

    // Count occurrences of each value in input array
    if (gid < n) {
        count[input[gid]] += 1;  // Injected WAW data race here
    }
    __syncthreads();

    // Prefix sum to determine final positions
    for (int s = 1; s < 256; s <<= 1) {
        if (tid + s < 256) {
            count[tid + s] += count[tid];
        }
        __syncthreads();
    }

    // Write sorted values to output array
    if (gid < n) {
        int value = input[gid];
        atomicSub(&count[value], 1);
        output[count[value]] = value;
    }
}
