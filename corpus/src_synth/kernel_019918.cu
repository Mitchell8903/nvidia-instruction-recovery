// task: Multiply matrix by constant vector column-wise (double).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, double* B, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Change from < to <=
        B[idx] *= A[idx];
    }
}
