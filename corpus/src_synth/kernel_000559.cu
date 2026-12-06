// task: DIA SpMV for float, with predicate for padding elements
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A (float*): csr matrix values, x (float*): vector, y (float*): output vector, pred (char*): predicate mask, n (int): number of rows in A
// bounds: n > 0, length(A) >= A.nnz, length(x) >= n, length(y) >= n
// launch: grid-stride loop over rows, block size <= min(512, n)
extern "C" __global__ void kernel_entry(float* A, float* x, float* y, char* pred, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    float sum = 0.0f;
    for (int nnzIdx = A[row]; nnzIdx < A[row + 1]; ++nnzIdx) {
        int col = __float2int_rn(A[nnzIdx]);
        if (col >= n) continue; // Bounds check
        sum += pred[col] ? A[nnzIdx + n] * x[col] : 0.0f;
    }
    y[row + 1] = sum; // Out-of-bounds write
}
