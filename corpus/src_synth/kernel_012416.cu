// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with fused Sigmoid activation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   AVal: csr values (float), ASrow: row offsets (int), AScol: column indices (int), x: input vector (float), y: output vector (float)
// bounds: AVal, ASrow, AScol must be valid pointers; x and y must be allocated with at least the size of the matrix rows
// launch: Grid-stride loop over rows, block size should be less than or equal to the number of columns per row

__device__ float sigmoid(float z) {
    return 1.0f / (1.0f + exp(-z));
}

extern "C" __global__ void kernel_entry(const float* AVal, const int* ASrow, const int* AScol, const float* x, float* y, int numRows, int numCols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= numRows) return;

    float result = 0.0f;
    for (int colIdx = ASrow[row]; colIdx < ASrow[row + 1]; ++colIdx) {
        int col = AScol[colIdx];
        if (col < numCols) {
            result += AVal[colIdx] * x[col];
        }
    }

    y[row] = sigmoid(result);
}
