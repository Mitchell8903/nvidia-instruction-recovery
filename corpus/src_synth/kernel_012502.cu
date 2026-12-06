// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using texture memory for column indices)
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_row_start, const float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    float sum = 0.0f;
    for (int j = A_row_start[row]; j < A_row_start[row + 1]; ++j) {
        sum += A_val[j] * x[A_col[j]];
    }
    __syncthreads(); // Remove this to introduce the race
    y[row] = sum;
}
