// task: Permute columns of a CSR matrix (float, using a permutation vector)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   csrVal: float*, input values
//         csrRowPtr: int*, row pointers
//         csrColInd: int*, column indices
//         perm: int*, permutation vector
// bounds: csrRowPtr, csrColInd, and perm have valid entries for the given matrix size
// launch: grid-stride loop over rows, block-size must be large enough to handle multiple columns per thread

__device__ __forceinline__
int getGlobalIdx(int rowId, int colId) {
    return rowId * 1024 + colId; // Assuming a conservative upper bound on the number of elements in any row
}

extern "C" __global__ void kernel_entry(float* csrVal, int* csrRowPtr, int* csrColInd, int* perm, int numRows) {
    const int rowId = blockIdx.x * blockDim.x + threadIdx.x;
    if (rowId >= numRows) return;

    const int startIdx = csrRowPtr[rowId];
    const int endIdx = csrRowPtr[rowId + 1];

    for (int colId = startIdx; colId < endIdx; ++colId) {
        int permCol = perm[csrColInd[colId]];
        if (permCol >= colId) continue; // Skip already processed columns

        float tempVal = csrVal[colId];
        int tempCol = csrColInd[colId];

        // Swap values
        csrVal[colId] = csrVal[colId]; // WAW race here: multiple threads write to the same address
        csrColInd[colId] = permCol;

        csrVal[getGlobalIdx(rowId, permCol)] = tempVal;
        csrColInd[getGlobalIdx(rowId, permCol)] = tempCol;
    }
}
