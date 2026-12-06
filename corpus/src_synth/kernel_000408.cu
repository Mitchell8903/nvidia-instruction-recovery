// task: Element-wise matrix minimum with a scalar (C[i][j]=min(A[i][j], val)) float
// injection_type: waw_data_race

// args: A[input] - pointer to input matrix, val[input] - value to compare against, C[output] - pointer to output matrix, rows[input] - number of rows in matrices, cols[input] - number of columns in matrices
// bounds: rows > 0, cols > 0, A and C are allocated with at least rows*cols elements each
// launch: (rows + block_dim.y - 1) / block_dim.y, block_dim.x * block_dim.y

extern "C" __global__ void kernel_entry(float* A, float val, float* C, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        float a_val = A[row * cols + col];
        C[row * cols + col] = fminf(a_val, val); // Removed atomicAdd and if guard
    }
}
