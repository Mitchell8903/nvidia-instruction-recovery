// task: Convert CSR to DIA format (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dataIn: input CSR values, indPtrIn: input CSR row pointers, indicesIn: input CSR column indices, 
//        nRows: number of rows, nCols: number of columns, nnz: number of non-zero elements,
//        diaDataOut: output DIA format data, diagOffsetsOut: output DIA format diagonal offsets
// bounds: nRows > 0, nCols > 0, nnz > 0, indPtrIn[0] == 0, indPtrIn[nRows] == nnz
// launch: grid stride loop over rows

extern "C" __global__ void kernel_entry(float* dataIn, int* indPtrIn, int* indicesIn,
                                       int nRows, int nCols, int nnz,
                                       float* diaDataOut, int* diagOffsetsOut) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nRows) return;

    int start = indPtrIn[row];
    int end = indPtrIn[row + 1];

    for (int i = start; i < end; ++i) {
        int col = indicesIn[i];
        int diagOffset = row - col;
        if (diagOffset >= 0 && diagOffset < nCols) {
            int index = diagOffsetsOut[diagOffset] * nRows + row;
            // Removed __syncthreads() here
            diaDataOut[index] = dataIn[i];
        }
    }
}
