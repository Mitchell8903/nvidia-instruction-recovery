// task: Precompute inverse sqrt of a matrix (S^(-1/2)) via eigenvalue decomposition, double precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   mat - input matrix, n - size of the matrix
// bounds: n > 0, mat is symmetric positive definite
// launch: (1,1), no shared memory needed

extern "C" __global__ void kernel_entry(double *mat, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    double value = mat[idx];
    // Perform inverse square root operation
    if (value > 0) {
        __syncthreads(); // Added synchronization barrier
        value = 1.0 / sqrt(value);
        mat[idx] = value;
    }
}
