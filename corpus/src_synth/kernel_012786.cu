// task: Sparse matrix-vector multiply (CSR, float, y=A*x, where row_ptr is in `__constant__` memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val: values of the sparse matrix in CSR format (float)
//         A_col: column indices of the sparse matrix in CSR format (int)
//         row_ptr: starting index of each row in the sparse matrix (const int)
//         x: input vector (float)
//         y: output vector (float)
// bounds: A_val, A_col, and x must be at least as long as specified by the non-zero count
// launch: grid size should be 1, block size is determined by the number of rows to process
extern "C" __global__ void kernel_entry(float* A_val, int* A_col, const int* row_ptr, float* x, float* y) {
    int row = blockIdx.x;
    if (row >= gridDim.x) return;

    long long start = static_cast<long long>(row_ptr[row]);
    long long end = static_cast<long long>(row_ptr[row + 1]);

    float sum = 0.0f;
    for (long long i = start; i <= end; ++i) { // Change '<' to '<='
        int col = A_col[i];
        float val = A_val[i];
        sum += val * x[col];
    }

    y[row] = sum;
}
