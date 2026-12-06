// task: Perform matrix-vector product for sparse matrix in ELLPACK format (float, `y=A*x`)
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(float* y, const float* A_val, const int* A_row_ptr, const int* A_col_idx, const float* x, int n, int nnz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float sum = 0.0f;
        for (int j = A_row_ptr[idx]; j < A_row_ptr[idx + 1]; ++j) {
            sum += A_val[j] * x[A_col_idx[j]];
        }
        // Injected vulnerability: remove atomic write and conditional guard
        y[idx] = sum;  // Non-atomic write without serialization
    }
}
