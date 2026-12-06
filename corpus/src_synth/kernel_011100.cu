// task: Block-level bitonic sort for int32 keys.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   keys: input array of int32 keys, n: number of elements
// bounds: n must be a power of two
// launch: 1D block, size = log2(n), grid size = n / (block_size * 2)
extern "C" __global__ void kernel_entry(int* keys, int n) {
    __shared__ int sdata[256];

    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int gid = bid * blockDim.x;

    // Load data into shared memory
    if (gid + tid < n) {
        sdata[tid] = keys[gid + tid];
    }
    __syncthreads();

    // Bitonic sort within the block
    for (unsigned int s = 1; s < blockDim.x; s *= 2) {
        unsigned int cmp = tid ^ s;
        if (cmp > tid && cmp < blockDim.x) {
            if ((tid & s) == 0) {
                if (sdata[tid] > sdata[cmp]) {
                    int temp = sdata[tid];
                    sdata[tid] = sdata[cmp];
                    sdata[cmp] = temp;
                }
            } else {
                if (sdata[tid] < sdata[cmp]) {
                    int temp = sdata[tid];
                    sdata[tid] = sdata[cmp];
                    sdata[cmp] = temp;
                }
            }
        }
    }

    // Remove the sync thread
    // __syncthreads();

    // Write sorted data back to global memory
    if (gid + tid < n) {
        keys[gid + tid] = sdata[tid];
    }
}
