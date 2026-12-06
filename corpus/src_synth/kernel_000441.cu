// task: Vector element-wise reciprocal with zero check (B[i]=A[i]==0 ? 0 : 1.0/A[i]) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, float* B, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        float a_val = A[idx];
        __syncthreads(); // Introduce the race by removing this barrier
        B[idx] = (a_val == 0.0f) ? 0.0f : 1.0f / a_val;
    }
}
