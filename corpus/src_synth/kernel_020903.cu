// task: In-place element-wise square root (A[i]=sqrt(A[i]))
// injection_type: safe

#include <cuda_runtime.h>

__device__ float safe_sqrt(float x) {
    return max(x, 0.0f);
}

extern "C" __global__ void kernel_entry(float* A, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        A[idx] = sqrt(safe_sqrt(A[idx]));
    }
}
