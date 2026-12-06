// task: CEM solve system using preconditioned conjugate gradient (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - matrix in CSR format, x - input vector, b - right-hand side vector, alpha - learning rate, beta - momentum coefficient, z - auxiliary vector, r - residual vector, p - search direction vector, v - temporary vector, tmp - temporary scalar
// bounds: A has n rows and m columns, x, b, z, r, p, v have size n
// launch: grid size (1, 1), block size (n, 1)
extern "C" __global__ void kernel_entry(double* A_val, int* A_row_ptr, int* A_col_idx, double* x, double* b, double alpha, double beta, double* z, double* r, double* p, double* v, double* tmp) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < A_row_ptr[idx + 1]) {
        int row = A_col_idx[idx];
        __syncthreads();

        // Compute z[row] and r[row]
        double sum_z = 0.0;
        double sum_r = b[row];
        for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
            int col = A_col_idx[j];
            if (col == row) {
                sum_z += alpha * x[col] * z[col];
                sum_r -= A_val[j] * x[col];
            }
        }
        __syncthreads();

        z[idx] = sum_z; // Injected plain non-atomic write
        r[idx] = sum_r;

        // Compute p[row]
        double sum_p = 0.0;
        for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
            int col = A_col_idx[j];
            if (col == row) {
                sum_p += A_val[j] * p[col];
            }
        }
        __syncthreads();

        p[idx] = r[idx] + beta * p[idx];

        // Compute v[row]
        double sum_v = 0.0;
        for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
            int col = A_col_idx[j];
            if (col == row) {
                sum_v += A_val[j] * v[col];
            }
        }
        __syncthreads();

        v[idx] = alpha * p[idx];

        // Compute tmp
        *tmp = 0.0;
        for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
            int col = A_col_idx[j];
            if (col == row) {
                *tmp += v[col] * z[col];
            }
        }
        __syncthreads();
    }

    __syncthreads();

    // Update x and p
    if (idx < A_row_ptr[idx + 1]) {
        int row = A_col_idx[idx];
        double scale = *tmp;
        for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
            int col = A_col_idx[j];
            x[col] += alpha * p[col];
        }
    }

    __syncthreads();

    // Update r
    if (idx < A_row_ptr[idx + 1]) {
        int row = A_col_idx[idx];
        double scale = -alpha;
        for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
            int col = A_col_idx[j];
            r[col] += scale * v[col];
        }
    }

    __syncthreads();
}
