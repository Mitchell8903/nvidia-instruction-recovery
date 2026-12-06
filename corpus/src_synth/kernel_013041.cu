// task: Fused element-wise multiply and add with bias (C[i]=A[i]*B[i]+Bias) for float
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, const float Bias, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= N) return;

    float temp = A[index] * B[index]; // Read phase
    __syncthreads(); // Missing synchronization barrier
    C[index] = temp + Bias; // Write phase
}
