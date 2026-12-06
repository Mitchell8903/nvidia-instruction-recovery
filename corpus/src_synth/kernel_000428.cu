// task: Matrix element-wise conditional add (C[i][j]=A[i][j]+val if A[i][j]>threshold) float
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* C, const float* A, float val, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long N = gridDim.x * blockDim.x;

    if (idx >= N * N) return;

    int row = idx / N;
    int col = idx % N;

    C[row * N + col] = A[row * N + col] > threshold ? A[row * N + col] + val : A[row * N + col];
    C[(row * N + col) + 1] = 0; // Out-of-bounds write
}
