// task: Min reduction of 1D int array
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int n, int* output) {
    // Local memory to hold a copy of the input values
    __shared__ int sdata[256];

    // Thread ID within block and global index
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory with bounds checking
    if (gid < n) {
        sdata[tid] = input[gid];
    } else {
        sdata[tid] = 0;  // Initialize to avoid reading uninitialized memory
    }

    // Perform reduction in shared memory without synchronization
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
    }

    // Write result to global memory if thread is the first in block
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
