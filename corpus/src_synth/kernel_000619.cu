// task: Sparse matrix transpose from COO to COO sorted by column (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   cooRow[]    - input row indices of sparse matrix in COO format (int)
//         cooCol[]    - input column indices of sparse matrix in COO format (int)
//         cooVal[]    - input values of sparse matrix in COO format (float)
//         nNonZero  - number of non-zero elements in the sparse matrix (int)
// bounds: nNonZero > 0, all indices in [0, rows), cols
// launch: gridDim.x = (nNonZero + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(int* cooRow, int* cooCol, float* cooVal, int nNonZero) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nNonZero) {
        int row = cooRow[idx];
        int col = cooCol[idx];
        float val = cooVal[idx];

        // Bounds check
        if (row >= 0 && row < nNonZero && col >= 0 && col < nNonZero) {
            // Transpose and sort by column
            __threadfence(); // Removed syncthreads()
            cooRow[idx] = col;
            cooCol[idx] = row;
            cooVal[idx] = val;
        }
    }
}
