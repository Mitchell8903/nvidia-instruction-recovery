// task: Sparse matrix-vector multiply (COO, float, y=A*x, using a custom hash function for atomic target indices)
// injection_type: oob_write

// args:   A_row_indices: row indices of the COO matrix, A_col_indices: column indices of the COO matrix, A_values: values of the COO matrix, x: input vector, y: output vector, N: size of vectors, M: number of non-zero elements in the COO matrix
// bounds: A_row_indices[i] and A_col_indices[i] are within [0, N), 0 <= i < M; 0 <= x[j] < N for all j
// launch: gridDim.x * blockDim.x >= M

extern "C" __global__ void kernel_entry(
    const int* A_row_indices,
    const int* A_col_indices,
    const float* A_values,
    const float* x,
    float* y,
    int N,
    int M
) {
    __shared__ float shared_y[256];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }

    shared_y[threadIdx.x] = 0.0f;

    for (long long i = 0; i < M; ++i) {
        if (A_row_indices[i] == idx) {
            int col_idx = A_col_indices[i];
            if (col_idx >= N) {
                continue;
            }
            shared_y[threadIdx.x] += A_values[i] * x[col_idx]; // Original line
            shared_y[threadIdx.x + 1] = A_values[i] * x[col_idx]; // OOB write vulnerability
        }
    }

    __syncthreads();

    y[idx] = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        if (threadIdx.x + i < N) {
            atomicAdd(&y[idx], shared_y[i]);
        }
    }
}
