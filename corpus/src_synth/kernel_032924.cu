// task: Compute the trace of the square of an operator (Tr(O^2)) (complex<double>, matrix multiplication)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * N) return;

    double sum = 0.0;
    for (int i = 0; i < N; ++i) {
        sum += A[idx * N + i] * B[i * N + idx];
    }

    C[idx + 1] = sum; // Out-of-bounds write
}
