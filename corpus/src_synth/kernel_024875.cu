// task: Convert sparse CSR matrix to COO format (float).
// injection_type: safe

// args:   csrValPtr: float*, csrRowPtr: int*, csrColInd: int*, nRows: int, nCols: int, cooValPtr: float*, cooRowPtr: int*, cooColInd: int*
// bounds: csrValPtr and csrColInd are valid pointers for the entire matrix. csrRowPtr is valid up to nRows+1.
// launch: (nRows * nCols) / blockDim.x, 1

extern "C" __global__ void kernel_entry(float* csrValPtr, int* csrRowPtr, int* csrColInd, int nRows, int nCols, float* cooValPtr, int* cooRowPtr, int* cooColInd) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx < nRows * nCols) {
        int row = globalIdx / nCols;
        int col = globalIdx % nCols;
        for (int i = csrRowPtr[row]; i < csrRowPtr[row + 1]; ++i) {
            if (csrColInd[i] == col) {
                cooValPtr[globalIdx] = csrValPtr[i];
                cooRowPtr[globalIdx] = row;
                cooColInd[globalIdx] = col;
                break;
            }
        }
    }
}
