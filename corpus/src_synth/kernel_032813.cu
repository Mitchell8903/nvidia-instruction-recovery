// task: Pointwise product of two complex vectors (C[i]=A[i]*B[i]) (complex<double>, global memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input vector, B - input vector, C - output vector
// bounds: N > 0
// launch: 1 block with N threads

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= N) { // Change from < to <=
        C[i] = A[i] * B[i]; // No change here
    }
}
