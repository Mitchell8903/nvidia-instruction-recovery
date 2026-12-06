// task: Jacobian of measurement function H (H_ij = dh_i/dx_j, double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   H - output matrix to store the Jacobian, x - input vector, y - measurement vector
// bounds: H is a m x n matrix, x is an n-vector, y is an m-vector
// launch: grid stride loop over all elements of H

__device__ double dh_dx(double yi, double xi) {
    // Example Jacobian element computation
    return 2 * yi * xi;
}

extern "C" __global__ void kernel_entry(double* H, const double* x, const double* y, int m, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < m && j <= n) {  // Injection: change '<' to '<='
        H[i * n + j] = dh_dx(y[i], x[j]);
    }
}
