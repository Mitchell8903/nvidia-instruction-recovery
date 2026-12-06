// task: Fused element-wise multiplication of three vectors (D[i]=A[i]*B[i]*C[i])
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* A, int len,
    float* B, int offB,
    float* C, int offC,
    float* D) {
    
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(len)) return;

    __shared__ float s_A[256];
    __shared__ float s_B[256];
    __shared__ float s_C[256];

    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    // Load data into shared memory
    if (idx < len) {
        s_A[tid] = A[idx];
        s_B[tid] = B[idx + offB];
        s_C[tid] = C[idx + offC];
    } else {
        s_A[tid] = 0.0f;
        s_B[tid] = 0.0f;
        s_C[tid] = 0.0f;
    }
    
    // Introduce barrier divergence
    if (tid < 128) { __syncthreads(); }

    // Perform element-wise multiplication in shared memory
    if (idx < len) {
        D[idx] = s_A[tid] * s_B[tid] * s_C[tid];
    }

    __syncthreads();
}
