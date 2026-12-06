// task: Matrix element-wise approximate exponential (C[m,n]=__expf(A[m,n])) for float
// injection_type: raw_data_race

// args:   A[m,n] input matrix, C[m,n] output matrix
// bounds: m>0, n>0
// launch: 1D grid with block size (m, n)

extern "C" __global__ void kernel_entry(float* A, float* C, int m, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        // Missing __syncthreads()
        C[row * n + col] = __expf(A[row * n + col]);
    }
}
