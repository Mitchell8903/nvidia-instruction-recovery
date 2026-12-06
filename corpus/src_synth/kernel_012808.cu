// task: Sparse matrix in-place scale by column vector (CSR, float, A_ij = A_ij * c_j)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* h_values, const float* h_c, float* h_A, int* h_rowPtr, int* h_colInd, int rows, int cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        for (int k = h_rowPtr[row]; k < h_rowPtr[row + 1]; ++k) {
            if (h_colInd[k] == col) {
                h_A[k] *= h_c[col];
                break;
            }
        }
    }
}
