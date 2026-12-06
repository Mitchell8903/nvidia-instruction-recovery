// task: Triangular system solve (x=inv(L)*b) float, single block row solve
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   L (float*): input lower triangular matrix, b (float*): input vector, x (float*): output vector
// bounds: L is n*n, b and x are length n
// launch: 1 block with blockDim.x >= n

__device__ void triangular_solve_row(const float* __restrict__ L, const float* __restrict__ b, float* __restrict__ x, int n, int row) {
    if (row <= n) { // OOB READ introduced here
        float sum = b[row];
        for (int j = 0; j < row; ++j) {
            sum -= L[row * n + j] * x[j];
        }
        x[row] = sum / L[row * n + row];
    }
}

extern "C" __global__ void kernel_entry(const float* __restrict__ L, const float* __restrict__ b, float* __restrict__ x, int n) {
    triangular_solve_row(L, b, x, n, blockIdx.x);
}
