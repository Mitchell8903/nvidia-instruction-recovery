// task: Fused element-wise add and multiply (C[i]= (A[i]+B[i])*D[i] ) for float
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float fused_add_multiply(float a, float b, float d) {
    return (a + b) * d;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, const float* D, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    if (threadIdx.x < 32) { // Introduce barrier divergence
        __syncthreads();
    }

    C[idx] = fused_add_multiply(A[idx], B[idx], D[idx]);
}
