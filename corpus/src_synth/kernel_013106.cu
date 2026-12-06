// task: Matrix element-wise reciprocal with clamping (C[m,n]=1/max(A[m,n], epsilon)) for float
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int m, int n, float epsilon) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < m && idy < n) {
        float value = A[idx * n + idy];
        C[idx * n + idy] = 1.0f / max(value, epsilon); // Removed __syncthreads()
    }
}
