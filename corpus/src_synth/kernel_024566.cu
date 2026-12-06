// task: Compute column-wise mean of float feature matrix X.
// injection_type: oob_read

#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// args:   X (input feature matrix), numRows (number of rows in X), numCols (number of columns in X)
// bounds: numRows and numCols are non-negative integers.
// launch: gridDim.x = (numRows + BLOCK_SIZE - 1) / BLOCK_SIZE, blockDim.x = BLOCK_SIZE
extern "C" __global__ void kernel_entry(float* X, int numRows, int numCols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    if (row < numRows) {
        for (int col = 0; col <= numCols; ++col) { // Injected out-of-bounds read
            sum += X[row + col * numRows];
        }
    }

    __shared__ float sharedSum[BLOCK_SIZE];
    int tid = threadIdx.x;
    sharedSum[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedSum[tid] += sharedSum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        X[row * numCols] = sharedSum[0];
    }
}
