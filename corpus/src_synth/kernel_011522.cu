// task: Atomic bitwise AND reduction to a global `unsigned int`
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(unsigned int *input, unsigned int *output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int nthreads = blockDim.x;

    // Load shared memory
    extern __shared__ unsigned int sdata[];
    sdata[tid] = input[bid * nthreads + tid];
    
    // Grid-stride reduction
    for (int s = nthreads / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] &= sdata[tid + s];
        }
        // Removed the synchronization barrier here to introduce WAR
    }

    // Write result for this block to global memory
    output[bid] = sdata[0];
}
