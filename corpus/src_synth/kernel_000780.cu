// task: CSR SpMV where row pointer array is split into segments for better cache locality (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   csrRowPtr: Pointer to row pointer array, csrColInd: Pointer to column index array, csrVal: Pointer to value array, x: Input vector, y: Output vector
// bounds: csrRowPtr must be valid for 0 <= i < numRows + 1, csrColInd and csrVal must be valid for 0 <= j < csrRowPtr[i+1], x and y must be valid for 0 <= k < n
// launch: gridDim.x * blockDim.x >= numRows

extern "C" __global__ void kernel_entry(float* csrRowPtr, int* csrColInd, float* csrVal, float* x, float* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < csrRowPtr[gridDim.x * blockDim.x]) {
        const int start = csrRowPtr[row];
        const int end = csrRowPtr[row + 1];
        float sum = 0.0f;
        for (int j = start; j <= end; ++j) { // Change to <=
            const int col = csrColInd[j];
            sum += csrVal[j] * x[col]; // Change to out of bounds
        }
        y[row] = sum;
    }
}
