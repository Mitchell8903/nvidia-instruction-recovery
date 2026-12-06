// task: Perform a cell-wise dot product of two float3 vectors (A.B)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    float dot_product = 0.0f;
    for (int i = 0; i < 3; ++i) {
        dot_product += A[tid * 3 + i] * B[tid * 3 + i];
    }
    
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    C[tid] = dot_product;
}
