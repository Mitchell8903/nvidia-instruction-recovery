// task: FEM global assembly with atomic additions (double)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *A, double *B, double *C, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double sum = 0.0;
    for (long long i = 0; i <= n; ++i) { // Change this line
        if (idx != i) {
            sum += A[i] * B[idx - i];
        }
    }

    atomicAdd(&C[idx], sum);
}
