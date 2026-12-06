// task: ELL SpMV for double (y=A*x)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_val: values of the ELL matrix, A_row_ptr: row pointers of the ELL matrix, A_col_ind: column indices of the ELL matrix, x: input vector, y: output vector
// bounds: A_val, A_row_ptr, A_col_ind, x must be valid arrays; y must have enough space for the result
// launch: 1D grid with block size that fits both A_val and x

__device__ double dot_product(const double* vec1, const double* vec2, int length) {
    double sum = 0.0;
    for (int i = 0; i < length; ++i) {
        sum += vec1[i] * vec2[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const double* A_val, const int* A_row_ptr, const int* A_col_ind, const double* x, double* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < A_row_ptr[gridDim.x]) {
        long long start = A_row_ptr[row];
        long long end = A_row_ptr[row + 1];
        __shared__ double shared_val[256];
        __shared__ int shared_ind[256];

        // Load data into shared memory
        int idx = threadIdx.x;
        if (start + idx < end) {
            shared_val[idx] = A_val[start + idx];
            shared_ind[idx] = A_col_ind[start + idx];
        } else {
            shared_val[idx] = 0.0;
            shared_ind[idx] = -1; // Invalid column index
        }

        // Remove the syncthreads here to introduce WAR data race
        // __syncthreads();

        // Compute dot product for the row
        y[row] = dot_product(shared_val, x + shared_ind[0], end - start);

        __syncthreads();
    }
}
