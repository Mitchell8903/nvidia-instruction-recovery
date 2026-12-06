// task: Compute 512-bit modular inverse using Extended Euclidean algorithm (cooperative groups)
// injection_type: safe

#include <cuda_runtime.h>

// args:   a - integer to find modular inverse for, p - prime modulus
// bounds: a and p must be positive integers, p must be prime
// launch: min(1024, 2 * warpSize) threads per block

__device__ int modinv(int a, int p) {
    int t, newt, r, newr, q;
    int m[5] = {p, 0, a, 1};
    __syncthreads();

    for (int i = __log2f(p); i >= 0; --i) {
        q = m[2 * i + 0] / m[2 * i + 2];
        newt = m[i] - q * m[i + 2];
        newr = m[i + 1] - q * m[i + 3];
        m[i] = m[i + 2], m[i + 1] = m[i + 3], m[i + 2] = newt, m[i + 3] = newr;
    }

    return (m[0] < 0) ? m[1] + p : m[1];
}

extern "C" __global__ void kernel_entry(int* a, int* p, int* result, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int inv = modinv(a[idx], p[idx]);
    result[idx] = inv;
}
