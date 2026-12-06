// task: Vector copy using __ldg for input (B[i]=A[i]) float
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float ldg(const float *ptr) {
    return __ldg(ptr);
}

extern "C" __global__ void kernel_entry(const float *A, float *B, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (; idx <= N; idx += gridDim.x * blockDim.x) {  // Out-of-bounds read
        B[idx] = ldg(&A[idx]);
    }
}
