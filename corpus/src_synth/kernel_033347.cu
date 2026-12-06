// task: Compute 256-bit modular inverse `(a^-1)%m` (Extended Euclidean, with `__shfl_up_sync`)
// injection_type: safe

#include <cuda_runtime.h>

// args:   a - input value, m - modulus, r - output result
// bounds: a and m are positive integers, 1 <= a < m
// launch: gridDim.x * blockDim.x >= (m + 256 - 1) / 256

extern "C" __global__ void kernel_entry(int* a, int* m, int* r) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)*m) return;

    __shared__ int s_a[1];
    __shared__ int s_m[1];
    __shared__ int s_r[1];
    __shared__ int s_q[1];

    s_a[0] = a[idx];
    s_m[0] = m[idx];
    __syncthreads();

    if (s_a[0] == 1) {
        s_r[0] = idx;
        s_q[0] = 0;
    } else {
        s_r[0] = 0;
        s_q[0] = idx;
    }
    __syncthreads();

    for (int i = 256; i > 1; i >>= 1) {
        int r = __shfl_up_sync(0xFFFFFFFF, s_r[0], i - 1);
        int q = __shfl_up_sync(0xFFFFFFFF, s_q[0], i - 1);
        if (idx >= i - 1 && idx < i) {
            s_r[0] = r;
            s_q[0] = q;
        } else {
            s_r[0] = s_r[0] * s_m[0];
            s_q[0] = s_q[0] * s_a[0];
        }
        __syncthreads();
    }

    if (idx == 0) r[idx] = s_r[0];
}
