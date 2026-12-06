// task: Sparse matrix-vector multiply (DIA, double, y=A*x)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_dia_data - pointer to the diagonal elements of the DIA matrix
//         A_dia_ptr  - pointer to the offsets of the diagonals
//         x          - input vector
//         y          - output vector
// bounds: A_dia_ptr[0] = num_diagonals, A_dia_ptr[i+1]-A_dia_ptr[i] = length of i-th diagonal
// launch: 1D grid, num_elements per thread

extern "C" __global__ void kernel_entry(const double* A_dia_data, const int* A_dia_ptr, const double* x, double* y) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= A_dia_ptr[0]) return;

    double sum = 0.0;
    for (int i = A_dia_ptr[idx]; i < A_dia_ptr[idx+1]; ++i) {
        sum += A_dia_data[i] * x[idx];
    }

    if (threadIdx.x % 2 == 0) __syncthreads();

    y[idx] = sum;
}
