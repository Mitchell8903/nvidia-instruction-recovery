// task: Matrix add with a broadcast vector (C[i][j]=A[i][j]+B[i]) row-wise broadcast float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, B - input broadcast vector, C - output matrix
// bounds: A and B must be at least grid.x*block.x elements in size; C must have at least grid.x*block.x rows with block.x columns
// launch: gridDim.x = number of rows; blockDim.x = number of columns per row

extern "C" __global__ void kernel_entry(float* A, float* B, float* C) {
    int row = blockIdx.x;
    int col = threadIdx.x;

    if (row < gridDim.x && col < blockDim.x) {
        // Remove the synchronization barrier
        // __syncthreads();
        C[row * blockDim.x + col] = A[row * blockDim.x + col] + B[col];
    }
}
