// task: Batched modular exponentiation (m^e mod N) with Montgomery multiplication.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   m - input integer array of size n, e - input exponent array of size n, N - modulus, output - output array of size n
// bounds: m[i] and e[i] are within [0, 2^31), N is a positive odd integer within [0, 2^32)
// launch: gridDim.x * blockDim.x >= n

__device__ void montgomery_multiply(long long a, long long b, long long n, long long* result) {
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    __shared__ long long s_a[32], s_b[32];

    s_a[tid] = (tid < 32) ? (a >> (tid * 4)) : 0;
    s_b[tid] = (tid < 32) ? (b >> (tid * 4)) : 0;

    __syncthreads();

    long long t = 0;
    for (int i = 0; i <= 64; ++i) { // Changed to i <= 64
        if ((tid + i) >= 32) continue;
        t += s_a[tid] * s_b[tid + i];
        __syncthreads();
        for (int j = 1; j <= 5; ++j) {
            if ((tid + j) < 32) t += s_b[tid + j - 1] * s_a[tid + i + j];
            __syncthreads();
        }
    }

    t %= n;
    result[tid] = (tid < 8) ? (t >> (tid * 4)) : 0;

    __syncthreads();

    for (int offset = 8; offset < 32; offset *= 2) {
        if ((tid + offset) >= 32) continue;
        result[tid] += result[tid + offset];
        __syncthreads();
    }

    result[tid] %= n;

    __syncthreads();

    if (tid == 0) *result = result[0];
}

extern "C" __global__ void kernel_entry(long long* m, long long* e, long long N, long long* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int i = bid + tid;

    if (i >= n) return;

    long long a = 1;
    long long b = m[i];
    long long e_i = e[i];

    montgomery_multiply(a, b, N, &a);
    for (int j = 0; j < 32; ++j) {
        if ((e_i >> j) & 1) {
            montgomery_multiply(a, a, N, &a);
            montgomery_multiply(a, b, N, &a);
        } else {
            montgomery_multiply(a, a, N, &a);
        }
    }

    output[i] = a;
}
