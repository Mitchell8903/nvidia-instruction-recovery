// task: Graph Laplacian SpMV (float, CSR)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input vector, csrVal - values of the sparse matrix, csrRowPtr - row pointers, csrColInd - column indices, y - output vector, n - number of rows
// bounds: 0 <= i < n for all accesses to x and y, 0 <= j < csrRowPtr[i+1] for all accesses to csrVal and csrColInd
// launch: (n/256 + 1) * 256 threads

__device__ float compute_laplacian_value(float* x, float* csrVal, int* csrRowPtr, int* csrColInd, int i, int j) {
    if (i == j) {
        return -x[i] + __ldg(&csrVal[csrRowPtr[j]]);
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* x, float* csrVal, int* csrRowPtr, int* csrColInd, float* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float sum = 0.0f;
        for (int j = __ldg(&csrRowPtr[idx]); j < __ldg(&csrRowPtr[idx + 1]); ++j) {
            sum += compute_laplacian_value(x, csrVal, csrRowPtr, csrColInd, idx, __ldg(&csrColInd[j]));
        }
        y[idx] = sum;
    }
}
