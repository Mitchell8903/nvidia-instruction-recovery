// task: Batched vector absolute difference (C_b[i]=abs(A_b[i]-B_b[i])) for float
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float abs_diff(float a, float b) {
    return fmaxf(a - b, b - a);
}

extern "C" __global__ void kernel_entry(const float* A_b, const float* B_b, float* C_b, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    
    if (i < N) {
        C_b[i] = abs_diff(A_b[i], B_b[i]);
    }
}
