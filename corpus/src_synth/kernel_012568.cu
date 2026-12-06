// task: Compute sparse matrix trace (CSR, float, sum of diagonal elements)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val: float* - Pointer to the values array of the CSR matrix
//        row_ptr: int* - Pointer to the row pointer array of the CSR matrix
//        col_ind: int* - Pointer to the column index array of the CSR matrix
//        diag_sum: float* - Pointer to the result scalar for the sum of diagonal elements
// bounds: A_val and col_ind arrays are valid for indices 0 to N-1, where N is the number of non-zero elements
// launch: Grid size should be large enough to cover all rows (block size determines the stride)
extern "C" __global__ void kernel_entry(const float* A_val, const int* row_ptr, const int* col_ind, float* diag_sum) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= row_ptr[gridDim.x]) {  // Vulnerability: changed '<' to '<='
        int start = row_ptr[i];
        int end = row_ptr[i+1];
        for (; start < end; ++start) {
            if (col_ind[start] == i) {
                atomicAdd(diag_sum, A_val[start]);
                break;
            }
        }
    }
}
