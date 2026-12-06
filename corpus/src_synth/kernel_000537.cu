// task: COO SpMV for double, with explicit L2 cache hint for output vector
// injection_type: safe

#include <cuda_runtime.h>

// args:   Acoo: COO format of matrix A, sizeA: number of non-zero elements in A, x: input vector, y: output vector
// bounds: Acoo->row and Acoo->col are within [0, M-1], where M is the number of rows or columns in the matrix
// launch: gridDim.x * blockDim.x >= sizeA
extern "C" __global__ void kernel_entry(const double* Acoo_val, const int* Acoo_row, const int* Acoo_col, int sizeA, const double* x, double* y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sizeA) return;

    __shared__ double shared_y[256];
    shared_y[threadIdx.x] = 0.0;
    __syncthreads();

    for (int i = 0; i < sizeA; ++i) {
        int row = Acoo_row[i];
        int col = Acoo_col[i];
        if (col == idx) {
            shared_y[threadIdx.x] += Acoo_val[i] * x[row];
        }
    }

    __syncthreads();
    y[idx] = __ldca(&shared_y[threadIdx.x]);
}
