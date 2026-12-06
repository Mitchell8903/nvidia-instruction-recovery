// task: Element-wise minimum (C[i]=min(A[i],B[i])), float32.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float minf(float a, float b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(const float *A, const float *B, float *C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(N)) C[idx] = minf(A[idx], B[idx]); // Out-of-bounds write
}
