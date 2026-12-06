// task: Vector square root (C[i]=sqrt(A[i]))
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float safe_sqrt(float x) {
    if (x <= 0.0f)
        return 0.0f;
    return sqrt(x);
}

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Removed __syncthreads() to create WAR
        C[idx] = safe_sqrt(A[idx]);
    }
}
