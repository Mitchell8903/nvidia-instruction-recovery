// task: Vector element-wise lgamma (B[i]=lgamma(A[i])) float
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    B[idx] = lgamma(A[idx]);
}
