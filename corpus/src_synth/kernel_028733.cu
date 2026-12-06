// task: Raster element-wise square root (C[i]=sqrt(A[i]), float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array of floats, C - output array of floats
// bounds: A and C are at least gridDim.x * blockDim.x elements long
// launch: 1D grid and block sizes

__device__ float safe_sqrt(float x) {
    return max(x, 0.0f); // Ensure non-negative for sqrt
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(size)) {
        return; // Bounds check
    }
    
    C[idx] = safe_sqrt(A[idx]);
}
