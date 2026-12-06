// task: Tensor element-wise minimum (C[i]=min(A[i],B[i]))
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float min_f(float a, float b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) {
        return;
    }
    
    // Missing synchronization barrier
    C[idx] = min_f(A[idx], B[idx]);  // WAR: Write before read due to missing __syncthreads()
}
