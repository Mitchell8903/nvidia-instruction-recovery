// task: CSR SpMV for int, computing element-wise logical AND of A and x (boolean logic)
// injection_type: oob_read

extern "C" __global__ void kernel_entry(
    const long long* csr_row_ptr,
    const long long* csr_col_idx,
    const char* x,
    char* y,
    int num_rows
) {
    __shared__ char shared_x[256];
    __shared__ char shared_y[256];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    if (row < num_rows) {
        long long start_idx = csr_row_ptr[row];
        long long end_idx = csr_row_ptr[row + 1];

        for (long long idx = start_idx + tid; idx <= end_idx; idx += blockDim.x) { // Change '<' to '<='
            shared_x[tid] = x[idx]; // No change here, but the loop now goes one past the end
            __syncthreads();

            if (tid == 0) {
                y[row] &= shared_x[0];
                for (int i = 1; i < blockDim.x; ++i) {
                    y[row] &= shared_x[i];
                }
            }
        }

        __syncthreads();
    }
}
