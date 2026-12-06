// task: Perform Givens rotation step for double matrix.
// injection_type: safe

#include <cuda_runtime.h>

__device__ void apply_givens_rotation(double* A, long long i1, long long j1, double c, double s) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= i1 && idx < i1 + 2) {
        double a1 = A[idx + i1 * (i1 + 1)];
        double a2 = A[idx + j1 * (j1 + 1)];
        A[idx + i1 * (i1 + 1)] = c * a1 - s * a2;
        A[idx + j1 * (j1 + 1)] = s * a1 + c * a2;
    }
}

extern "C" __global__ void kernel_entry(double* A, long long i1, long long j1, double c, double s) {
    apply_givens_rotation(A, i1, j1, c, s);
}
