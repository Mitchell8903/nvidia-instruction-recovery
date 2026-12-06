// task: Element-wise bitwise AND (C[i]=A[i] & B[i]), int32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N && threadIdx.x % 2 == 0) { // Introduce barrier divergence
        C[idx] = A[idx] & B[idx];
        __syncthreads();
    }
}
