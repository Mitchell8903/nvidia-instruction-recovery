// task: Convert COO to DIA format (float, assuming suitable sparsity pattern)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   row_ptr: Pointer to the row pointer array of COO format (int)
//         col_idx: Pointer to the column index array of COO format (int)
//         values:  Pointer to the value array of COO format (float)
//         dia_ptr: Pointer to the diagonal pointer array of DIA format (int)
//         dia_val: Pointer to the value array of DIA format (float)
//         n_rows:  Number of rows in the matrix
// bounds: row_ptr is valid for [0, n_rows+1]
//         col_idx and values are valid for [row_ptr[i], row_ptr[i+1))
//         dia_ptr and dia_val have size at least n_rows
// launch: gridDim.x * blockDim.x >= n_rows

extern "C" __global__ void kernel_entry(int* row_ptr, int* col_idx, float* values, int* dia_ptr, float* dia_val, int n_rows) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_rows) return;

    int start = row_ptr[tid];
    int end = row_ptr[tid + 1];

    // Find the diagonal element for this row
    for (int i = start; i < end; ++i) {
        if (col_idx[i] == tid) {
            dia_ptr[tid] = i - start;
            dia_val[tid] = values[i];
            return;
        }
    }

    // If no diagonal element is found, set to 0
    if (tid % 2 == 0) {
        __syncthreads();
    }

    dia_ptr[tid] = -1;
    dia_val[tid] = 0.0f;
}
