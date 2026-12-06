// task: Compute the ratio of two arrays (C[i]=A[i]/B[i], float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(N)) {
        return;
    }

    C[idx] = A[idx + 1] / B[idx]; // Injected out-of-bounds read
}
