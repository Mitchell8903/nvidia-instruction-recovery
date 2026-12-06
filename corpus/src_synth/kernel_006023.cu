// task: Batched polynomial ring element addition (A+B) in R_q = Z_q[X]/(X^N+1).
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array of polynomials a0, ..., a(N-1)
//         B - input array of polynomials b0, ..., b(N-1)
//         C - output array of polynomials c0, ..., c(N-1), where ci = ai + bi mod q
//         N - degree of the polynomial ring (power of 2)
//         q - modulus (prime number)
// bounds: A, B, and C must point to arrays of size N * num_polys
// launch: gridDim.x = ceil(num_polys / blockDim.x), blockDim.x = any positive integer

__device__ void add_mod_pq(const int a, const int b, const int q, int& c) {
    c = (a + b) % q;
}

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int N, int q, int num_polys) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_polys) return;

    for (long long i = 0; i < N; ++i) {
        add_mod_pq(A[idx * N + i], B[idx * N + i], q, C[idx * N + i]);
    }
}
