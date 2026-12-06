// task: COO SpMV with dynamic work assignment for threads to non-zeros (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   val: pointer to float values of non-zero elements, ind: pointer to int indices of non-zero elements, rowPtr: pointer to int row pointers of the matrix, x: pointer to input vector x, y: pointer to output vector y, nRows: number of rows in the matrix
// bounds: none
// launch: grid size (1, 1), block size (blockSize, 1)

extern "C" __global__ void kernel_entry(const float* val, const int* ind, const int* rowPtr, const float* x, float* y, int nRows) {
    int tid = threadIdx.x;
    int startRow = blockIdx.y * blockDim.x + tid;

    while (startRow < nRows) {
        int endRow = startRow + blockDim.x > nRows ? nRows : startRow + blockDim.x;
        for (int row = startRow; row < endRow; ++row) {
            y[row] = 0.0f;
            int startCol = rowPtr[row];
            int endCol = rowPtr[row + 1];

            for (int j = startCol; j <= endCol; ++j) { // OOB READ
                y[row] += val[j] * x[ind[j]];
            }
        }
        __syncthreads();
        startRow += blockDim.x * gridDim.y;
    }
}
