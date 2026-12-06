// task: Column-wise bitwise AND reduction of 2D `unsigned int` matrix
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix (unsigned int)
// bounds: width and height must be power of 2, width * height <= gridDim.x * blockDim.x
// launch: width x height grid with at least one block per column

extern "C" __global__ void kernel_entry(unsigned int* A) {
    __shared__ unsigned int sdata[32];

    // Load data into shared memory
    const unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    const unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < blockDim.y && col < blockDim.x) {
        sdata[threadIdx.x] = A[col * blockDim.y + row];
    }
    __syncthreads();

    // Perform reduction
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] &= sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        A[blockIdx.x * blockDim.y] = sdata[0];
    }
}
