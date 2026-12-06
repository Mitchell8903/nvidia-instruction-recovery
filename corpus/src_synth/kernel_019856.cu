// task: Diagonalize small sub-matrices for Davidson algorithm (double precision).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   mat - input square matrix, n - size of the matrix, out - output diagonal elements
// bounds: mat must be at least n*n in size, out must have space for n elements
// launch: gridDim.x * blockDim.x >= n, blockDim.x must be a divisor of n

extern "C" __global__ void kernel_entry(const double* mat, int n, double* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Change to out-of-bounds read
        out[idx] = mat[idx * n + idx]; // Extract diagonal elements
    }
}
