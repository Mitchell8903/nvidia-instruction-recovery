// task: Sparse lower triangular matrix-vector product (CSR, double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   M - number of rows, N - number of columns, nnz - number of non-zero elements,
//         csrRowPtr - pointer to CSR row pointers, csrColInd - pointer to CSR column indices,
//         csrVal - pointer to CSR values, x - input vector, y - output vector
// bounds: M > 0, N > 0, nnz <= M * N
// launch: gridDim.x = (M + blockDim.x - 1) / blockDim.x, blockDim.x > 0
extern "C" __global__ void kernel_entry(int M, int N, int nnz,
                                       const int* csrRowPtr, const int* csrColInd, const double* csrVal,
                                       const double* x, double* y)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M) {
        double sum = 0.0;
        for (int j = csrRowPtr[row]; j < csrRowPtr[row + 1]; ++j) {
            int col = csrColInd[j];
            if (col >= row) continue; // Lower triangular matrix condition
            sum += csrVal[j] * x[col]; // Removed __syncthreads() here
        }
        y[row] = sum;
    }
}
