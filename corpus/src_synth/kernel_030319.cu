// task: FEM evaluate basis function gradients at quadrature points (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float linear_basis_gradient(float x, int i) {
    return (i == 0) ? -1.0f : 1.0f;
}

extern "C" __global__ void kernel_entry(const float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        for (int i = 0; i <= n; ++i) {  // Injection: changed '<' to '<='
            y[idx * n + i] = linear_basis_gradient(x[idx], i);
        }
    }
}
