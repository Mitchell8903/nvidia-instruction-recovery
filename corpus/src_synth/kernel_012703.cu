// task: Sparse matrix-vector multiply (CSR, float, y=A*x, for PageRank iteration)
// injection_type: divergent_thread

extern "C" __global__ void kernel_entry(float* A_val_ptr, int* A_col_ind_ptr, int* A_row_ptr, float* x, float* y) {
    const int N = A_row_ptr[blockDim.x];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    float sum = 0.0f;
    for (int j = A_row_ptr[idx]; j < A_row_ptr[idx + 1]; ++j) {
        sum += A_val_ptr[j] * x[A_col_ind_ptr[j]];
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    y[idx] = sum;
}
