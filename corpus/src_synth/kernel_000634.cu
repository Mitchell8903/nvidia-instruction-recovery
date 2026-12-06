// task: Extract row from CSR matrix to a dense vector (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A_val: pointer to float values of the CSR matrix
//         A_rowPtr: pointer to int row pointers of the CSR matrix
//         A_colInd: pointer to int column indices of the CSR matrix
//         dest: pointer to destination float vector for extracted row
//         rowIdx: index of the row to extract
//         nnzRow: number of non-zero elements in the specified row
// bounds: rowIdx < num_rows, 0 <= A_rowPtr[rowIdx+1] - A_rowPtr[rowIdx]
// launch: grid-stride loop over columns within a row
extern "C" __global__ void kernel_entry(const float* A_val, const int* A_rowPtr, const int* A_colInd, float* dest, int rowIdx, int nnzRow) {
    long long col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < nnzRow) {
        // Injected WAW data race
        dest[col] = 0.0f; // Plain non-atomic write instead of atomicAdd
    }
}
