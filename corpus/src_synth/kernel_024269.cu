// task: Linear 1D interpolation (C[i] = A[i] + frac * (A[i+1]-A[i]))
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float interpolate(float a, float b, float frac) {
    return a + frac * (b - a);
}

extern "C" __global__ void kernel_entry(
    const float* A, 
    float* C, 
    int size, 
    float frac
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= size) {  // Injection: remove the bounds guard
        C[idx] = interpolate(A[idx], A[idx + 1], frac);  // Injection: out-of-bounds write here
    }
}
