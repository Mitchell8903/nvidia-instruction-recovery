// task: Sparse matrix in-place decrement values where row index is odd (CSR, float)
// injection_type: oob_write

// args:   data: CSR matrix values array, rowPtr: CSR matrix row pointers, colInd: CSR matrix column indices, nRows: number of rows in the matrix
// bounds: rowPtr is a valid pointer to an array of nRows + 1 integers; colInd and data are valid pointers to arrays such that colInd[i] < nCols for all i in [0, nnz), where nnz is the number of non-zero elements
// launch: grid-stride loop over rows

extern "C" __global__ void kernel_entry(float* data, int* rowPtr, int* colInd, int nRows) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int i = tid; i < nRows; i += stride) {
        if (i % 2 == 1) {
            int start = rowPtr[i];
            int end = rowPtr[i + 1];
            for (int j = start; j <= end; ++j) { // Change '<' to '<='
                data[j] -= 1.0f;
            }
        }
    }
}
