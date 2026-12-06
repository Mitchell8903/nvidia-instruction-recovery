// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using a lookup table for x values)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_row, float* x, float* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= A_row[gridDim.x]) return;

    float sum = 0.0f;
    for (int j = A_row[row]; j <= A_row[row + 1]; ++j) { // Modify this line
        int col = A_col[j];
        sum += A_val[j] * x[col];
    }
    y[row] = sum;
}
