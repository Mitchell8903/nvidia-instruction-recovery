// task: Max reduction of 1D int array using warp-level `__shfl_down_sync`
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array to reduce
// bounds: N - number of elements in A, must be power of two
// launch: grid stride loop required, block size 32

extern "C" __global__ void kernel_entry(int* A, int N) {
    extern __shared__ int sdata[];
    
    // Load data into shared memory
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        sdata[tid] = A[i];
    } else {
        sdata[tid] = 0;  // Initialize to zero for out-of-bounds indices
    }

    // Perform warp-level reduction
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
    }

    // Write result for this block to global memory without synchronization
    A[blockIdx.x] = sdata[0];
}
