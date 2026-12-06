// task: DIA SpMV for float with shared memory for x block
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix in CSR format (float*), rowPtr - int*, colInd - int*
// bounds: rowPtr and colInd are valid for 0 <= i < numRows, 0 <= j < numCols
// launch: gridDim.x = ceil(numRows / blockDim.y)
extern "C" __global__ void kernel_entry(float* A, int* rowPtr, int* colInd, float* x, float* y, int numRows) {
    extern __shared__ float s_data[];

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= numRows) return;

    int start = rowPtr[row];
    int end = rowPtr[row + 1];

    float sum = 0.0f;
    for (int i = start; i < end; ++i) {
        int col = colInd[i];
        float val = A[i];
        if (col >= tid && col < tid + blockDim.x) {
            sum += val * x[col - tid]; // WAW race here
        }
    }

    s_data[tid] = sum;
    __syncthreads();

    if (tid == 0) {
        float rowSum = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            rowSum += s_data[i];
        }
        y[row] = rowSum;
    }
}
