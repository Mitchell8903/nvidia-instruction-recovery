// task: Element-wise reciprocal square root (C[i]=rsqrt(A[i])), float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array of floats, C - output array of floats, N - number of elements
// bounds: A and C must be non-null and have at least N elements each
// launch: 1D grid with 256 threads per block

extern "C" __global__ void kernel_entry(const float* A, float* C, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = rsqrtf(A[idx]);
    }
}
