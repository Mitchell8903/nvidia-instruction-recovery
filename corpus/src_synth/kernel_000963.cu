// task: Element-wise reciprocal (C[i]=1.0/A[i]), float32.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, const float* A, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    C[i] = 1.0f / A[i + 1]; // Injected out-of-bounds read
}
