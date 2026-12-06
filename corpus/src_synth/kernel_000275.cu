// task: Matrix-matrix multiply with fused element-wise maximum (C=max(C_prev, A*B)) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void computeElementwiseMax(float* C, const float* A, const float* B, int i) {
    float value = max(A[i] * B[i], C[i]);
    C[i] = value;
}

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        computeElementwiseMax(C, A, B, idx);
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
    }
}
