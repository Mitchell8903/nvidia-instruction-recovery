// task: Element-wise square root (C[i]=sqrt(A[i])), float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A (input array), C (output array)
// bounds: both arrays are of size N, with N > 0
// launch: grid-stride loop over i from 0 to N-1

__device__ float safe_sqrt(float x) {
    return sqrtf(max(x, 0.0f));
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = safe_sqrt(A[i]);
    }
}
