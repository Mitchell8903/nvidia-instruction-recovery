// task: Sparse matrix-vector product (ELL, float) for Jacobian_approx * dX
// injection_type: safe

#include <cuda_runtime.h>

// args:   ell_col_indices: column indices of non-zero elements (int*),
//         ell_values:    values of non-zero elements (float*),
//         ell_row_offsets: offsets to the start of each row (int*),
//         dX:            input vector (const float*),
//         dy:            output vector (float*)
// bounds: ell_col_indices and ell_values must be at least as long as ell_row_offsets[row] - ell_row_offsets[row+1]
// launch: gridDim.x * blockDim.x >= max(ell_row_offsets[nrows])
extern "C" __global__ void kernel_entry(const int* ell_col_indices, const float* ell_values,
                                       const int* ell_row_offsets, const float* dX, float* dy) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= ell_row_offsets[0]) {
        return;
    }

    float sum = 0.0f;
    for (int j = ell_row_offsets[row]; j < ell_row_offsets[row + 1]; ++j) {
        int col = ell_col_indices[j];
        sum += ell_values[j] * dX[col];
    }
    dy[row] = sum;
}
