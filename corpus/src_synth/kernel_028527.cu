// task: Compute sparse matrix-vector product (SPMV) for float embeddings (COO format)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* emb_val, int emb_num_rows, int emb_dim,
    const int* row_ptr, const int* col_ind, const float* vec,
    float* out) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= emb_num_rows) return;

    float sum = 0.0f;
    for (long long i = row_ptr[row]; i < row_ptr[row + 1]; ++i) {
        int col = col_ind[i];
        sum += emb_val[i] * vec[col];
    }
    
    out[row] = sum;
}
