// task: Sparse matrix-vector multiply (ELL, float, y=A*x, using padded columns)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_val - pointer to values in ELL format
//         A_colind - pointer to column indices in ELL format
//         x - input vector
//         y - output vector
// bounds: A_val and A_colind are padded such that the last element of each row is zero.
// launch: 1 block per row, grid stride loop over rows
extern "C" __global__ void kernel_entry(const float* A_val, const int* A_colind, const float* x, float* y) {
    const int row = blockIdx.x;
    const int col_count = blockDim.x;

    extern __shared__ float s_x[];

    // Load x values into shared memory
    if (threadIdx.x < col_count) {
        s_x[threadIdx.x] = x[row * col_count + threadIdx.x];
    }
    __syncthreads();

    // Initialize y to zero for this row
    y[row] = 0.0f;

    // Perform sparse matrix-vector multiplication
    if (A_colind[row] < col_count) {
        int start = A_colind[row];
        int end = A_colind[row + 1];
        for (int i = start; i < end; ++i) {
            y[row] += A_val[i * col_count + threadIdx.x] * s_x[A_colind[i]];
        }
    }

    __syncthreads();
}
