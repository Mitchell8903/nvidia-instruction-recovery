// task: Sparse matrix-vector multiply (DIA, float, y=A*x, using `__ballot_sync` for active threads)
// injection_type: war_data_race

// args:   A_val    - [float*] Values of non-zero elements in DIA format
//         A_rowptr - [int*] Row pointers indicating the start of each row in DIA format
//         x        - [float*] Input vector
//         y        - [float*] Output vector
// bounds: gridDim.x * blockDim.x >= rows, blockDim.x > 0
// launch: rows must be a multiple of blockDim.x

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_rowptr, const float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    __shared__ float shared_y[256];
    shared_y[threadIdx.x] = 0.0f;
    // Removed __syncthreads()

    for (int i = A_rowptr[row]; i < A_rowptr[row + 1]; ++i) {
        int col = A_val[i * 3] - row; // Extract column index from DIA format
        if (col >= 0 && col < blockDim.x) {
            shared_y[threadIdx.x] += A_val[i * 3 + 2] * x[col];
        }
    }

    // Removed __syncthreads()
    atomicAdd(&y[row], shared_y[threadIdx.x]);
}
