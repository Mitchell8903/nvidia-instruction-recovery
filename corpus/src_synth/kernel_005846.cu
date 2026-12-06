// task: Out-of-place modular multiplication (C = A * B mod N) for 4096-bit integers.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ __forceinline__ unsigned long long mod_mult(unsigned long long a, unsigned long long b, unsigned long long n) {
    unsigned long long result = 0;
    while (b > 0) {
        if (b & 1) {
            result += a;
            result %= n;
        }
        a <<= 1;
        if (a >= n) {
            a -= n;
        }
        b >>= 1;
    }
    return result;
}

extern "C" __global__ void kernel_entry(
    unsigned long long *A, 
    unsigned long long *B, 
    unsigned long long *C, 
    unsigned long long N, 
    int num_elements) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    C[idx] = mod_mult(A[idx], B[idx], N);
}
