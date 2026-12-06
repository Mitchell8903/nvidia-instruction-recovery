// task: Matrix block reordering (rearrange blocks of matrix) for float
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input matrix, output: reordered matrix, rows: number of rows, cols: number of columns, blockRows: rows per block, blockCols: columns per block
// bounds: 0 <= row < rows, 0 <= col < cols, blockRows divides rows, blockCols divides cols
// launch: (rows/blockRows + 1) * (cols/blockCols), min(32, cols/blockCols)

__device__ void reorderBlock(float* input, float* output, int row, int col, int rows, int cols, int blockRows, int blockCols) {
    int blockIdxRow = row / blockRows;
    int blockIdxCol = col / blockCols;
    int localRow = row % blockRows;
    int localCol = col % blockCols;

    if (row >= rows || col >= cols) return;

    // Calculate the destination position
    int destRow = blockIdxCol * blockRows + localRow;
    int destCol = blockIdxRow * blockCols + localCol;

    output[destRow * cols + destCol] = input[row * cols + col];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int rows, int cols, int blockRows, int blockCols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    reorderBlock(input, output, row, col, rows, cols, blockRows, blockCols);
}
