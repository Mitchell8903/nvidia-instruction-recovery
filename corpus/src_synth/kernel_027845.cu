// task: Calculate squared value of `float` audio samples (C[i] = A[i] * A[i])
// injection_type: safe

// args:   A - input audio samples, C - output squared values
// bounds: 0 <= i < N
// launch: N threads, 1 block

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    C[i] = A[i] * A[i];
}
