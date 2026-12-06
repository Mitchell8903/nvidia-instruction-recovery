// task: Compute 384-bit Montgomery reduction `(T*R^-1)%m` (in-place result, arbitrary precision)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   T = input array of size n, R = modulus value, m = modulus size in bits
// bounds: n >= 1, m % 32 == 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(char* T, int n, int R, int m) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const long long offset = idx * (m / 32);
    const long long base = R * offset;

    for (long long j = 0; j < m / 32; ++j) {
        __shared__ char s_T[128];
        if (threadIdx.x < m / 32) {
            s_T[threadIdx.x] = T[offset + j];
        }
        __syncthreads();

        long long carry = 0;
        for (long long k = 0; k < m / 32; ++k) {
            long long t = (s_T[k] * base + carry);
            s_T[k] = t % 256;
            carry = t / 256;
        }

        T[offset + j] = s_T[j + 1]; // Out-of-bounds write
    }
}
