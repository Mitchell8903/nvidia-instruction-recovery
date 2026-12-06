// task: Matrix scalar multiply in-place (A[m,n]*=S) for float
// injection_type: raw_data_race

// args:   A - input/output matrix of floats, m - number of rows, n - number of columns, S - scalar value
// bounds: m > 0, n > 0, S is defined
// launch: <<<m/n, n>>> for grid-stride loop

extern "C" __global__ void kernel_entry(float* A, int m, int n, float S) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        // Race condition introduced here: missing __syncthreads()
        A[row * n + col] *= S; // Read happens before write
    }
}
