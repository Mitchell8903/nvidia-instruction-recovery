// task: FEM SpMV CSR format (y=A*x, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   y - output vector [float*], A - matrix in CSR format [int*, int*, float*], x - input vector [float*], n - number of rows/columns [int]
// bounds: A must be in CSR format with valid indices and non-negative values, x must have at least n elements, y must have at least n elements
// launch: grid-stride loop over rows, block size should be >= 256 for efficiency

extern "C" __global__ void kernel_entry(float* y, int* Arow, int* Acol, float* Aval, float* x, int n) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        float sum = 0.0f;
        for (int i = Arow[row]; i < Arow[row + 1]; ++i) {
            int col = Acol[i];
            sum += Aval[i] * x[col];
        }
        y[row] = sum;
    }
}
