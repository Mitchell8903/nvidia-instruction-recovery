// task: Compute 256-bit modular inverse `(a^-1)%m` using Extended Euclidean algorithm
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* a, char* m, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    long long A = 256LL * (a[idx] >> 16) + ((a[idx] & 0xFF00) >> 8) + (a[idx] & 0xFF);
    long long M = 256LL * (m[idx] >> 16) + ((m[idx] & 0xFF00) >> 8) + (m[idx] & 0xFF);

    if (M <= 1 || A >= M) return;

    long long s = 0, t = 1, u = 1, v = 0;
    while (M != 0) {
        long long q = A / M, r = A % M, x = s - q * u, y = t - q * v;
        A = M, M = r, s = u, t = v, u = x, v = y;
    }

    if (threadIdx.x < 128) { __syncthreads(); } // Injected barrier divergence

    a[idx] = (char)(s & 0xFF) | ((char)((s >> 8) & 0xFF) << 8) | ((char)((s >> 16) & 0xFF) << 16);
}
