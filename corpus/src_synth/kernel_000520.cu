// task: CSR SpMV with vector x in global memory, float, row-per-warp
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_values: pointer to array of non-zero values (float)
//         A_rowPtr: pointer to array of row pointers (int)
//         A_colInd: pointer to array of column indices (int)
//         x:      pointer to input vector (float)
//         y:      pointer to output vector (float)
// bounds: A_values, A_rowPtr, A_colInd have valid CSR format
// launch: gridDim.x * blockDim.x should be at least number of rows in A
extern "C" __global__ void kernel_entry(float* A_values, int* A_rowPtr, int* A_colInd, float* x, float* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    const int start = A_rowPtr[row];
    const int end = A_rowPtr[row + 1];

    float sum = 0.0f;
    for (int j = start; j < end; ++j) {
        const int col = A_colInd[j];
        if (col % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        sum += A_values[j] * x[col];
    }

    y[row] = sum;
}
