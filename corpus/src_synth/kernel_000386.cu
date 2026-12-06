// task: Vector element-wise power (B[i]=pow(A[i], 2.0f)) float
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float pow2(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= N) {
        return;
    }
    
    B[i] = pow2(A[i + 1]); // Out-of-bounds read
}
