// task: Element-wise add (C[i]=A[i]+B[i]), float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = A[idx] + B[idx];
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
    C[idx] = sum;
}
