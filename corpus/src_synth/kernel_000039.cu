// task: Vector sum reduction (sum(A[i])) int
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int n) {
    extern __shared__ int sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        sdata[tid] = A[i];
    } else {
        sdata[tid] = 0;
    }

    // Reduction within a block without proper synchronization
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
    }

    __syncthreads();

    // Write result for this block to global memory
    if (tid == 0) {
        A[blockIdx.x] = sdata[0];
    }
}
