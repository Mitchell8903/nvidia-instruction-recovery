// task: Batched polynomial modular reduction (A mod X^N+1) for degree N=256.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ inline unsigned long long mul_mod(unsigned long long a, unsigned long long b, unsigned long long m) {
    unsigned long long result = 0;
    while (b > 0) {
        if (b % 2 == 1)
            result = (result + a) % m;
        a = (a << 1) % m;
        b >>= 1;
    }
    return result;
}

extern "C" __global__ void kernel_entry(const unsigned long long* A, unsigned long long* B, int N, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) {
        for (int j = 0; j <= N; ++j) {
            B[i * (N + 1) + j] = A[i * (N + 1) + j];
        }
        for (int j = N; j >= 0; --j) {
            if (j > 0) {
                B[i * (N + 1) + j - 1] = (B[i * (N + 1) + j - 1] - mul_mod(B[i * (N + 1) + j], A[i * (N + 1)], N + 1)) % (N + 1);
            }
        }
    }
}
