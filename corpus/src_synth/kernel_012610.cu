// task: Fill sparse matrix with constant value (COO, float, in-place update)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   coo_row - row indices of non-zero elements, type: int*, size: N
//         coo_col - column indices of non-zero elements, type: int*, size: N
//         coo_val - values of non-zero elements, type: float*, size: N
//         val     - constant value to fill in, type: float
//         rows    - number of rows in the matrix, type: int
//         cols    - number of columns in the matrix, type: int
// bounds: coo_row[i] and coo_col[i] are within [0, rows) and [0, cols) respectively for i = 0 to N-1
// launch: grid-stride loop with blockIdx.x, threadIdx.x, blockDim.x

extern "C" __global__ void kernel_entry(int* coo_row, int* coo_col, float* coo_val, float val, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        int row = idx / cols;
        int col = idx % cols;
        for (int i = 0; i < coo_row[row]; ++i) {
            if (coo_col[i] == col) {
                coo_val[i] = val; // WAW data race introduced here
                break;
            }
        }
    }
}
