// task: Simulate the effect of a unitary channel on a mixed state (complex<double>, U * rho * U_dag)
// injection_type: safe

#include <cuda_runtime.h>

__device__ void matmul(double* C, const double* A, const double* B, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            C[i * n + j] = 0.0;
            for (int k = 0; k < n; ++k) {
                C[i * n + j] += A[i * n + k] * B[k * n + j];
            }
        }
    }
}

extern "C" __global__ void kernel_entry(const double* U, const double* rho, double* result, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dim) {
        matmul(result + idx * dim, U + idx * dim, rho, dim);
    }
}
