// task: Reverse elements of a 2D float tensor along rows
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input 2D float array, output: pointer to output 2D float array, numRows: number of rows, numCols: number of columns
// bounds: 0 <= i < numRows, 0 <= j < numCols
// launch: (numRows, 1, 1), (min(512, numCols), 1, 1)
extern "C" __global__ void kernel_entry(float* input, float* output, int numRows, int numCols) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= numRows) return;

    for (int col = 0; col <= numCols / 2; ++col) { // Modified line
        int leftCol = col;
        int rightCol = numCols - col - 1;
        float temp = input[row * numCols + leftCol];
        output[row * numCols + leftCol] = input[row * numCols + rightCol]; // Out-of-bounds read
        output[row * numCols + rightCol] = temp;
    }
}
