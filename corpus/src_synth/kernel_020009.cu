// task: Perform block-sparse matrix-vector multiplication (double, ELLPACK-R format).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_val[0]: pointers to row data, A_col[1]: indices of non-zero elements, A_len[2]: number of rows, x[3]: input vector, y[4]: output vector
// bounds: A_val[0] must point to an array of double*, A_col[1] must point to an array of int*, A_len[2] must be a pointer to an int, x[3] and y[4] must be pointers to double arrays with length equal to the number of columns in the matrix
// launch: gridDim.x * blockDim.x >= A_len[2]

extern "C" __global__ void kernel_entry(double** A_val, int** A_col, int* A_len, double* x, double* y) {
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < A_len[0]) {
        double sum = 0.0;
        for (int j = 0; j < A_len[row]; ++j) {
            int col = A_col[row][j];
            sum += A_val[row][j] * x[col];
        }
        // Remove the synchronization barrier
        __syncthreads(); // Removed to introduce WAR race
        y[row] = sum;
    }
}
