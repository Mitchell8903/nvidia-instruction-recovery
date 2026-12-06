// task: Vector add (C[i]=A[i]+B[i])
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A[input array], B[input array], C[output array]
// bounds: 0 <= i < N, where N is the size of arrays A, B, and C
// launch: grid-stride loop with N elements

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N && threadIdx.x % 2 == 0) { // Divergent thread divergence at the barrier
        __syncthreads();
    }
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}
