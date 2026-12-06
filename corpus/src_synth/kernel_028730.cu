// task: Raster element-wise power scalar (C[i]=A[i]^s, float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float power(float a, float s) {
    return powf(a, s);
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int N, float s) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= N) {
        return;
    }
    
    C[i] = power(A[i], s);
}
