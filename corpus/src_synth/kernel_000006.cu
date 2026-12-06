// task: Vector subtract (C[i]=A[i]-B[i]) float
// injection_type: oob_write

#include <cuda_runtime.h>

// args: A - input vector 1, B - input vector 2, C - output vector, N - number of elements
// bounds: 0 <= i < N for all accesses
// launch: grid-stride loop, one thread per element

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    C[idx] = A[idx] - B[idx];  // OOB write here
}
