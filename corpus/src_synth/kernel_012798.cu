// task: Sparse matrix-matrix multiplication (CSR x CSR, float, C=A*B, output C is CSR, with bit manipulation for set intersection)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_colptr: pointer to column indices of matrix A
//         A_rowval: pointer to row values of matrix A
//         A_val:    pointer to non-zero values in matrix A
//         B_colptr: pointer to column indices of matrix B
//         B_rowval: pointer to row values of matrix B
//         B_val:    pointer to non-zero values in matrix B
// bounds: A and B are valid CSR matrices with the same number of rows.
// launch: grid-stride loop; block size should be multiples of warp size for efficiency

extern "C" __global__ void kernel_entry(
    const int* A_colptr,
    const int* A_rowval,
    const float* A_val,
    const int* B_colptr,
    const int* B_rowval,
    const float* B_val,
    int* C_colptr,
    int* C_rowval,
    float* C_val
) {
    extern __shared__ int shared_A[];
    extern __shared__ int shared_B[];

    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row >= A_colptr[gridDim.x] || col >= A_colptr[gridDim.x]) {
        return;
    }

    const int A_start = A_colptr[row];
    const int A_end = A_colptr[row + 1];

    const int B_start = B_colptr[col];
    const int B_end = B_colptr[col + 1];

    int shared_A_size = (A_end - A_start) * sizeof(int);
    int shared_B_size = (B_end - B_start) * sizeof(int);

    if (threadIdx.x < (A_end - A_start)) {
        shared_A[threadIdx.x] = A_rowval[A_start + threadIdx.x];
    }
    // Removed __syncthreads()

    if (threadIdx.y < (B_end - B_start)) {
        shared_B[threadIdx.y] = B_rowval[B_start + threadIdx.y];
    }

    float sum = 0.0f;

    for (int i = 0; i < blockDim.x * blockDim.y; ++i) {
        const int a_col = shared_A[i % (A_end - A_start)];
        const int b_row = shared_B[i / (B_end - B_start)];

        if (a_col == b_row) {
            sum += A_val[A_start + i % (A_end - A_start)] * B_val[B_start + i / (B_end - B_start)];
        }
    }

    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        C_colptr[row] = col;
        C_rowval[col] = sum;
    }
}
