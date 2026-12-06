// task: Conjugate Gradient iteration step (AX=b, float, using SpMV and dot products)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input vector, b - right-hand side vector, A - sparse matrix in CSR format, alpha - float scalar, beta - float scalar, x_next - output vector
// bounds: 0 <= i < n (n is the number of rows/columns in the matrix)
// launch: gridDim.x * blockDim.x should be greater than or equal to n

extern "C" __global__ void kernel_entry(float* x, float* b, float* A_val, int* A_col_ind, int* A_row_ptr, int n, float alpha, float beta, float* x_next) {
    __shared__ float s_x[256];
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        s_x[threadIdx.x] = 0.0f;
        for (int j = A_row_ptr[i]; j < A_row_ptr[i + 1]; ++j) {
            s_x[threadIdx.x] += A_val[j] * x[A_col_ind[j]];
        }
        __syncthreads();

        float local_sum = 0.0f;
        for (int k = 0; k <= threadIdx.x; ++k) {
            local_sum += s_x[k];
        }

        // Injected WAW race: remove the conditional guard
        x_next[i] = beta * x[i] + alpha * local_sum;
    }
}
