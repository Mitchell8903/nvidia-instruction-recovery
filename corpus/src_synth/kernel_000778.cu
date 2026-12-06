// task: CSR SpMV where values are stored as short and converted to float before multiplication
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   csrVal (short*): CSR values, csrRowPtr (int*): CSR row pointers, csrColIdx (int*): CSR column indices, x (float*): Input vector, y (float*): Output vector
// bounds: csrRowPtr[0] == 0 && csrRowPtr[numRows+1] == numNonZeros
// launch: at least one block per row, grid stride loop over rows

__device__ float convertToFloat(short value) {
    return static_cast<float>(value);
}

extern "C" __global__ void kernel_entry(const short* csrVal, const int* csrRowPtr, const int* csrColIdx, const float* x, float* y, int numRows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= numRows) return;

    float result = 0.0f;
    for (int i = csrRowPtr[row]; i <= csrRowPtr[row + 1]; ++i) { // Out-of-bounds write here
        result += convertToFloat(csrVal[i]) * x[csrColIdx[i]];
    }
    y[row] = result;
}
