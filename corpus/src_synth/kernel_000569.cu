// task: ELL SpMV for float, one thread per matrix row
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A: ell matrix data in shared memory, B: input vector, C: output vector
// bounds: A is a struct with fields {int row_ptr[], float col_val[], float row_val[]}, B and C are 1D arrays of floats
// launch: (rows, 1, 1)

__device__ void ell_spmv(const int* row_ptr, const float* col_val, const float* row_val, const float* B, float* C) {
    int row = blockIdx.x;
    int start = row_ptr[row];
    int end = row_ptr[row + 1];
    float sum = 0.0f;

    for (int i = start; i < end; ++i) {
        int col = col_val[i];
        sum += row_val[i] * B[col]; // Removed __syncthreads() here
    }

    C[row] = sum;
}

extern "C" __global__ void kernel_entry(const int* A_row_ptr, const float* A_col_val, const float* A_row_val, const float* B, float* C) {
    ell_spmv(A_row_ptr, A_col_val, A_row_val, B, C);
}
