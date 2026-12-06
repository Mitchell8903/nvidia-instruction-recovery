// task: Matrix element-wise square (C[i][j]=A[i][j]*A[i][j]) float
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(float* A, float* C, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        int idxA = row * cols + col;
        int idxC = idxA; // Assuming C is the same size as A
        __syncthreads();
        C[idxC] = A[idxA] * A[idxA]; // Removed atomic operation
        __syncthreads();
    }
}
