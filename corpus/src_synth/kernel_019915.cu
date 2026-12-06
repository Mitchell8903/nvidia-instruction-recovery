// task: Compute outer product of two vectors (double, C=u*v^T).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* u, double* v, double* C, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    for (int j = 0; j < n; ++j) {
        C[idx * n + j] = u[idx] * v[j];
    }
}
