// task: Assemble a sparse matrix row for an unstructured grid (int, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   outRow [output array to store the assembled row], indices [array of column indices], values [array of values corresponding to the columns], numNonZero [number of non-zero elements in the row], rowLength [total number of columns in the matrix]
// bounds: 0 <= indices[i] < rowLength for all i, 0 <= i < numNonZero
// launch: grid-stride loop, block size must be >= numNonZero

extern "C" __global__ void kernel_entry(int* outRow, int* indices, float* values, int numNonZero, int rowLength) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < numNonZero) {
        const int colIdx = indices[tid];
        const float val = values[tid];

        // Bounds check removed
        outRow[colIdx] = static_cast<int>(val);
    }
}
