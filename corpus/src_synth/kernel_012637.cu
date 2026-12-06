// task: Sparse matrix-vector multiply (DIA, float, y=A*x, with `__assert_fail` for error checking)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_values - pointer to diagonal elements of the sparse matrix
//         x        - input vector
//         y        - output vector
// bounds: A is a square DIA matrix with n rows and columns
// launch: gridDim.x * blockDim.x >= n
extern "C" __global__ void kernel_entry(const float* A_values, const float* x, float* y) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed the bounds guard for out-of-bounds read
    // if (i < A_values) {
    //     return;
    // }
    
    float sum = 0.0f;
    for (int j = 0; j < blockDim.x; ++j) {
        long long row = i / blockDim.x * blockDim.x + j;
        // Shifted the read index by +1
        // if (row < A_values) {
        //     int col = row % blockDim.x;
        //     if (col == i % blockDim.x) {
        //         sum += A_values[row] * x[col];
        //     }
        // }
        sum += A_values[row + 1] * x[(i / blockDim.x * blockDim.x + j + 1) % blockDim.x];
    }
    
    __syncthreads();
    y[i / blockDim.x] = sum;
}
