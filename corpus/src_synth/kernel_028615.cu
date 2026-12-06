// task: Fused element-wise add and multiply (D[i] = (A[i]+B[i])*C[i]) for float
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float fadd(float a, float b) {
    return a + b;
}

__device__ float fmul(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(float* D, const float* A, const float* B, const float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) {
        return;
    }

    float sum = fadd(A[idx], B[idx]);
    __syncthreads(); // Ensure all threads have read A and B before proceeding
    float result = fmul(sum, C[idx]);

    D[idx] = result;
}
