// task: Reduction to calculate product of powers (A[i]^P[i]) for float array
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* P, float* R, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    R[idx] = powf(A[idx], P[idx]);
}
