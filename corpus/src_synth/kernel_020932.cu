// task: Element-wise power with constant exponent (C[i]=A[i]^2.0)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args: A - input array of floats, C - output array of floats, N - number of elements
// bounds: 1 <= N
// launch: (N + 255) / 256

extern "C" __global__ void kernel_entry(float *A, float *C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        C[idx] = A[idx] * A[idx];
    }
}
