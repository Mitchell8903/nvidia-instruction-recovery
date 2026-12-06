// task: Element-wise square root of a float embedding vector (C[i] = sqrt(A[i]))
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(n)) {
        return;
    }
    
    C[idx + 1] = sqrtf(A[idx]); // Out-of-bounds write
}
