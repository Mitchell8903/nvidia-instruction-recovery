// task: CSR SpMV for symmetric matrix with lower triangle stored (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   r - output vector, x - input vector, csrRowPtr - row pointers of CSR, csrColIdx - column indices of CSR, csrVal - values of CSR, n - size of vectors/matrices
// bounds: 0 <= i < n for all valid accesses
// launch: 1 block with n threads

__device__ float dotProduct(const float* x, const int* rowPtr, const int* colIdx, const float* val, int startRow, int endRow) {
    float sum = 0.0f;
    for (int i = startRow; i < endRow; ++i) {
        for (int j = rowPtr[i]; j < rowPtr[i + 1]; ++j) {
            if (colIdx[j] >= i) {
                sum += val[j] * x[colIdx[j]];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* r, const float* x, const int* csrRowPtr, const int* csrColIdx, const float* csrVal, int n) {
    int tid = threadIdx.x;
    if (tid < n) {
        float result = dotProduct(x, csrRowPtr, csrColIdx, csrVal, tid + 1, tid); // Remove __syncthreads() and swap the order of read and write
        r[tid] = result;
    }
}
