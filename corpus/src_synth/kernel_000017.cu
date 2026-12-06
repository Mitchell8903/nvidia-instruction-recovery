// task: Vector element-wise product (C[i]=A[i]*B[i]) float
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input array of floats, B: input array of floats, C: output array of floats, N: number of elements
// bounds: N > 0, A and B must be at least N elements long, C must have space for at least N elements
// launch: grid-stride loop, linear memory access

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] * B[idx];
    }
}
