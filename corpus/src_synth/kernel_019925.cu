// task: Compute trace of a matrix using warp-level reduction (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input matrix, N: size of the matrix
// bounds: N must be a power of 2
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* A, int N) {
    __shared__ float sdata[32];

    // Index within the block
    unsigned int tid = threadIdx.x;
    // Index within the matrix
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < N) {
        sdata[tid] = A[i];
    } else {
        sdata[tid] = 0.0f; // Initialize unused elements to zero
    }
    __syncthreads();

    // Warp-level reduction
    for (unsigned int s = blockDim.x / 2; s > 31; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
    }

    // Finalize warp-level reduction for threads 0 to 31
    if (tid < 32) {
        sdata[tid] += sdata[tid + 32]; // Block size is a power of 2, so this is safe
        sdata[tid] += sdata[tid + 16];
        sdata[tid] += sdata[tid + 8];
        sdata[tid] += sdata[tid + 4];
        sdata[tid] += sdata[tid + 2];
        sdata[tid] += sdata[tid + 1];
    }
    __syncthreads(); // Missing syncthreads here

    // Write result for this block to global memory
    if (tid == 0) {
        A[blockIdx.x] = sdata[0];
    }
}
