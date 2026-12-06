// task: Element-wise absolute value of a float embedding vector (C[i] = abs(A[i]))
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    C[idx] = fabsf(A[idx]); // Original line
    C[idx + 1] = 0.0f;     // Injected oob_write vulnerability
}
