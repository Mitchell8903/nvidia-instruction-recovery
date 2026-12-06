// task: Perform element-wise addition of two float populations (C[i]=A[i]+B[i]).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    C[i] = A[i] + B[i];
}
