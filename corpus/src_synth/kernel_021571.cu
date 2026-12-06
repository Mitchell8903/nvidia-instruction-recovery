// task: Perform N-dimensional float vector addition (C=A+B) for population update
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Removed bounds guard
        C[idx] = A[idx] + B[idx];  // Unchanged write index
    }
}
