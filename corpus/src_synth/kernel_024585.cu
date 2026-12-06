// task: Compute gradient for linear regression with sparse CSR features (float).
// injection_type: safe

#include <cuda_runtime.h>

__device__ float dotProduct(float* x, float* y, int n) {
    float sum = 0;
    for (int i = 0; i < n; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int* rowPtr, int* colIdx, float* values, float* targets, float* weights, float* gradients, int numRows, int numCols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= numRows) return;

    float prediction = dotProduct(weights, values + rowPtr[row], numCols);
    float error = targets[row] - prediction;
    for (int i = rowPtr[row]; i < rowPtr[row + 1]; ++i) {
        int col = colIdx[i];
        gradients[col] += error * values[i];
    }
}
