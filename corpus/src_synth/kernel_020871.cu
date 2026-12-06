// task: Vector element-wise sign function (C[i]=sgn(A[i]))
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int sgn(float x) {
    return (x > 0.f) - (x < 0.f);
}

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Injected oob_read vulnerability
        C[idx] = sgn(A[idx]);
    }
}
