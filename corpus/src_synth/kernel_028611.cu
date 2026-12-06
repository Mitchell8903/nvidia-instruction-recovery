// task: Element-wise reciprocal of a half-precision embedding vector (C[i] = 1.0 / A[i])
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Introduce out-of-bounds write by changing "<" to "<="
        C[idx] = 1.0f / A[idx];
    }
}
