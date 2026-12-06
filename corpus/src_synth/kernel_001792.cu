// task: Block-level scan (prefix sum) for int32
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data_in: input array of integers
// bounds: grid_size * block_size must be <= size of data_in
// launch: one block per thread, linear execution
extern "C" __global__ void kernel_entry(int* data_in) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Load shared memory
    extern __shared__ int sdata[];
    sdata[tid] = data_in[bid * blockDim.x + tid];
    if (tid == 0) { __syncthreads(); }  // Divergent barrier

    // Scan
    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid >= s) {
            sdata[tid] += sdata[tid - s];
        }
        __syncthreads();
    }

    // Store result back to global memory
    data_in[bid * blockDim.x + tid] = sdata[tid];
}
