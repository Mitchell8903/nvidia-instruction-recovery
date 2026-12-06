// task: Batched CSR SpMV with shared memory caching for X (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: input vector (X), y: output vector (Y), csrRowPtr: row pointer of CSR, csrColInd: column index of CSR, csrVal: values of CSR
// bounds: |x| = n, |y| = n, csrRowPtr.length = n+1, csrColInd.length = nnz, csrVal.length = nnz (nnz is the number of non-zero elements in the matrix)
// launch: gridDim.x * blockDim.x >= n
extern "C" __global__ void kernel_entry(float* x, float* y, int* csrRowPtr, int* csrColInd, float* csrVal, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        float sum = 0.0f;
        for (int k = csrRowPtr[row]; k < csrRowPtr[row + 1]; ++k) {
            int col = csrColInd[k];
            if (col % 2 == 0) { // Divergent condition
                __syncthreads(); // Barrier inside divergent branch
            }
            sum += csrVal[k] * x[col];
        }
        y[row] = sum;
    }
}
