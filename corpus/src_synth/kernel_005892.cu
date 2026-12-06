// task: Batched 1024-bit modular addition (C = A + B mod N) with carry propagation.
// injection_type: divergent_thread

// args:   A - input array of 1024-bit numbers, each as a char[13] (128 bits), B - input array of 1024-bit numbers, each as a char[13], N - modulo number as a char[13], C - output array for the result
// bounds: A, B, N have equal length and are non-empty. C has enough space to hold the result.
// launch: grid size = (length of arrays + 255) / 256, block size = 256

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *A, char *B, char *N, char *C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 13) return;

    unsigned long long carry = 0;
    for (int i = 12; i >= 0; --i) {
        unsigned long long a = A[idx + i] + B[idx + i];
        carry += a > N[i];
        C[idx + i] = (char)((a % N[i]) & 0xFF);
        if (threadIdx.x < 64) { __syncthreads(); } // Injected barrier-divergence bug
    }
}
