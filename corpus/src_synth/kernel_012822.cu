// task: Vector logarithm (C[i]=log(A[i]))
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, float* C, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Injected out-of-bounds read vulnerability
    C[idx] = logf(A[idx + 1]); // Shift index by +1
}
