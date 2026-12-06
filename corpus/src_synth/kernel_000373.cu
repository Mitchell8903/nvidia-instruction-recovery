// task: Matrix element-wise floor (C[i][j]=floor(A[i][j])) double
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, C - output matrix, rows - number of rows, cols - number of columns
// bounds: 0 <= i < rows, 0 <= j < cols
// launch: at least one block per row

extern "C" __global__ void kernel_entry(double* A, double* C, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int i = idx / cols;
    int j = idx % cols;

    if (i < rows && j < cols) {
        C[i * cols + j] = floor(A[i * cols + j]); // Race condition introduced here
    }
}
