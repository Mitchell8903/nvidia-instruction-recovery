// task: Affinity Prop: Compute maximum `a(i,k') + s(i,k')` for all `k' != k` for `r` update
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float max_affinity(const float* a, const float* s, int i, int k, int N) {
    float max_val = -1e30f;
    for (int k_prime = 0; k_prime <= N; ++k_prime) { // Introduce out-of-bounds read
        if (k_prime != k) {
            max_val = fmaxf(max_val, a[i * N + k_prime] + s[i * N + k_prime]);
        }
    }
    return max_val;
}

extern "C" __global__ void kernel_entry(float* r, const float* a, const float* s, int M, int K) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;

    for (int k = 0; k < K; ++k) {
        r[i * K + k] = max_affinity(a, s, i, k, K);
    }
}
