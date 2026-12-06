// task: Compute element-wise absolute difference (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float abs_diff(float a, float b) {
    return fmaxf(a - b, b - a);
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        // Introduce WAR data race by removing the sync
        C[idx] = abs_diff(A[idx], B[idx]);
        __syncthreads();
    }
}
