// task: Batched reduction for L1 norm of multiple float vectors
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array of float vectors, n - number of vectors, d - dimension of each vector
// bounds: A is a 2D array with dimensions [n][d], n > 0, d > 0
// launch: 1 block per vector, threads = min(d, 256)
extern "C" __global__ void kernel_entry(float* A, int n, int d) {
    extern __shared__ float sdata[];

    // Thread index within the block
    int tid = threadIdx.x;
    // Vector index
    int vidx = blockIdx.x;

    if (vidx >= n) return;

    // Load vector elements into shared memory
    if (tid < d) {
        sdata[tid] = A[vidx * d + tid];
    }
    __syncthreads();

    // Reduce within the block using grid-stride loop
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        A[vidx * d] = sdata[0];
    }
}
