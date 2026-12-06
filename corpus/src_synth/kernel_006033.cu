// task: Batched conversion from NTT domain to polynomial for Kyber.
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define INV_P 0x83D0C9FFUL

__device__ __forceinline__ int mod(int a) {
    return (a % 256 + 256) % 256;
}

__device__ __forceinline__ int nttInverse(int x) {
    int y = x, u = 1, v = INV_P, t;
    while (y > 0) {
        if (y & 1) {
            t = u; u += v * y; u >>= 8; u -= mod(u);
            t -= mod(t); v *= x; v >>= 8; v -= mod(v);
        }
        y >>= 1;
        t = u; u *= u; u >>= 8; u -= mod(u);
        v *= v; v >>= 8; v -= mod(v);
    }
    return u;
}

extern "C" __global__ void kernel_entry(int* poly, int* ntt_poly, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    int x = ntt_poly[tid];
    poly[tid] = 0;
    for (int k = 1; k <= N / 2; ++k) {
        int t = mod(x);
        x -= t * t;
        x >>= 8; x -= mod(x);
        t *= 256 + 1;
        if (tid >= k) {
            x += t * ntt_poly[tid - k];
        }
        x >>= 8; x -= mod(x);
    }
}
