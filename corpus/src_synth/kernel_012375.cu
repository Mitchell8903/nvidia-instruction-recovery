// task: Sparse matrix-vector multiply (CSR, float, y=A*x, shared memory for x)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   Adata: CSR data array
//         Aptr:  CSR row pointer array
//         Acol:  CSR column index array
//         x:     Input vector
//         y:     Output vector
// bounds: A is m-by-n matrix, x is n-dimensional, y is m-dimensional, Adata, Aptr, and Acol are correctly allocated
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= 1

__device__ float dotProduct(float* x, int* col, int numElements) {
    float sum = 0.0f;
    for (int i = 0; i < numElements; ++i) {
        sum += x[col[i]];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* Adata, int* Aptr, int* Acol, float* x, float* y, int m, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m) {
        y[row] = 0.0f;
        for (int j = Aptr[row]; j < Aptr[row + 1]; ++j) {
            // Introduce a raw data race by removing the __syncthreads()
            y[row] += Adata[j] * x[Acol[j]];
        }
    }
}
