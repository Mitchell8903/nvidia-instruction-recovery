// task: Rectify `float` audio samples (C[i] = abs(A[i]))
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, const float* A, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    C[idx] = abs(A[idx]);
}
