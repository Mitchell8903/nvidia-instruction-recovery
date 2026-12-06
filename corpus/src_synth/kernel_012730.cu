// task: Element-wise subtract sparse matrix and scalar (CSR, float, C=A-s)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_val (values of the sparse matrix), A_rowPtr (row pointers), A_colInd (column indices), C_val (output values), N (number of rows in A and C)
// bounds: A_rowPtr is 0-based, A_colInd is 0-based, A_rowPtr[N] is within bounds for allocation
// launch: threads per block = grid stride loop

extern "C" __global__ void kernel_entry(float* A_val, int* A_rowPtr, int* A_colInd, float* C_val, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        for (int i = A_rowPtr[idx]; i <= A_rowPtr[idx + 1]; ++i) { // Change '<' to '<='
            C_val[A_colInd[i]] -= A_val[i];
        }
    }
}
