// task: Element-wise add (C[i]=A[i]+B[i]), float32, with stream processing (conceptual).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array
// bounds: A, B, and C must have at least N elements each
// launch: N threads in a single block

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N && threadIdx.x % 2 == 0) { // Divergent branch
        __syncthreads(); // Barrier divergence
    }
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}
