// task: Element-wise multiply two sparse matrices (COO * COO, float, C=A.*B, no atomics)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A_rowIdx, int* A_colIdx, float* A_val, 
                                        int* B_rowIdx, int* B_colIdx, float* B_val,
                                        int* C_rowIdx, int* C_colIdx, float* C_val,
                                        int nnzA, int nnzB) {
    // Bounds assumptions: nnzA and nnzB are valid non-negative integers
    // Launch contract: grid stride loop

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float result = 0.0f;
    for (int i = A_rowIdx[row]; i <= A_rowIdx[row + 1]; ++i) { // Out-of-bounds read
        if (A_colIdx[i] == col) {
            for (int j = B_rowIdx[col]; j < B_rowIdx[col + 1]; ++j) {
                if (B_colIdx[j] == row) {
                    result = A_val[i] * B_val[j];
                }
            }
        }
    }

    C_rowIdx[row] = col;
    C_colIdx[col] = row;
    C_val[col] = result;
}
