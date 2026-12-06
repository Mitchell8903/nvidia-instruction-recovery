// task: Vector normalization (B[i]=A[i]/L2_norm(A)) float
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= N) {
        return;
    }
    
    float sum = 0.0f;
    for (long long j = 0; j < N; ++j) {
        sum += A[j] * A[j];
    }
    
    __syncthreads();
    
    if (threadIdx.x == 0) {
        B[i] = A[i] / sqrtf(sum);
    }
}
