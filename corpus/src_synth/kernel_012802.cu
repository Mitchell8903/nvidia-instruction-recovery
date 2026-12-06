// task: Convert Sliced ELL to COO (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_ptr: input ELL matrix data array of floats
//         row_ptr: input ELL matrix row pointers array of ints
//         col_idx: input ELL matrix column indices array of ints
//         dst_val: output COO matrix values array of floats
//         dst_row: output COO matrix row indices array of ints
//         dst_col: output COO matrix column indices array of ints
// bounds: N <= 1024, M <= 1024
// launch: gridDim.x * blockDim.x == N * M

__device__ float ell_to_coo_value(float* src_ptr, int* row_ptr, int* col_idx, int i, int j) {
    int stride = row_ptr[i + 1] - row_ptr[i];
    for (int k = 0; k < stride; ++k) {
        if (col_idx[row_ptr[i] + k] == j) {
            return src_ptr[row_ptr[i] + k];
        }
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* src_ptr, int* row_ptr, int* col_idx, float* dst_val, int* dst_row, int* dst_col) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= gridDim.y * blockDim.y || j >= gridDim.x * blockDim.x) return;

    float value = ell_to_coo_value(src_ptr, row_ptr, col_idx, i, j);
    dst_val[i * gridDim.x * blockDim.x + j] = value;
    dst_row[i * gridDim.x * blockDim.x + j] = i;
    dst_col[i * gridDim.x * blockDim.x + j] = j;
}
