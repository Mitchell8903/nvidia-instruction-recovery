// task: Matrix element-wise ReLU (C[i][j]=max(0, A[i][j])) float
// injection_type: raw_data_race

// args:   A - input matrix, C - output matrix, rows - number of rows, cols - number of columns
// bounds: A and C must be at least rows x cols in size
// launch: (rows+31)/32 * (cols+31)/32

extern "C" __global__ void kernel_entry(float* A, float* C, int rows, int cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        C[row * cols + col] = fmaxf(0.0f, A[row * cols + col]);
    }
}
