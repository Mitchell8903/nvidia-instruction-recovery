// task: Compute sparse matrix eigenvalues (CSR, float, for small matrices, iterative)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - CSR matrix data array, n - number of rows/columns, x - initial guess vector, lambda - output eigenvalue
// bounds: n > 0, len(A.data) >= n^2, len(x) == n, len(lambda) == 1
// launch: at least one block with grid size (1,1), block size (n,n)
extern "C" __global__ void kernel_entry(float* A, int n, float* x, float* lambda) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        int col_idx = A[i*n] + idx;
        if (col_idx >= n) break;
        sum += A[col_idx+1] * x[col_idx];
    }
    // Removed __syncthreads() here to introduce WAR
    lambda[0] = sum / x[idx]; // Race condition introduced
}
