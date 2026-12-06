// task: Sparse matrix-vector multiply (CSR, float, y=A*x, output masked by a dense vector)
// injection_type: raw_data_race

// args:   AVal - values of the sparse matrix in CSR format
//         Aptr - row pointers for the sparse matrix in CSR format
//         Acol - column indices for the sparse matrix in CSR format
//         x    - input vector
//         y    - output vector (dense mask)
// bounds: AVal, Aptr, and Acol must have length equal to nnz + 1 where nnz is the number of non-zero elements
//         x and y must have length equal to n, where n is the dimension of the vector
// launch: gridDim.x * blockDim.x should be at least nnz
extern "C" __global__ void kernel_entry(const float* AVal, const int* Aptr, const int* Acol, const float* x, float* y) {
    extern __shared__ float s_y[];

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Aptr[blockDim.x]) return;

    float sum = 0.0f;
    for (int i = Aptr[idx]; i < Aptr[idx + 1]; ++i) {
        sum += AVal[i] * x[Acol[i]];
    }

    s_y[threadIdx.x] = sum;
    // Removed __syncthreads() here
    if (threadIdx.x == 0) {
        atomicAdd(y + blockIdx.x, s_y[0]);
    }
}
