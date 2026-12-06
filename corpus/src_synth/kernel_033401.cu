// task: Compute 512-bit Montgomery modular multiplication `(a*b*R^-1)%m` (texture memory for `R_inv`)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a - input number, b - input multiplier, m - modulus, R_inv - inverse of 2^512 mod m in texture memory
// bounds: a, b, and m are positive integers; a, b < m; R_inv is the inverse of 2^512 modulo m stored in texture memory
// launch: grid size should be at least ceil(m/512) to ensure all elements are processed

extern "C" __global__ void kernel_entry(const int* a, const int* b, const int* m, const float* R_inv, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *m) return;

    long long ai = 0, bi = 0, mi = 0;
    for (int i = 0; i < 16; ++i) {
        ai += (long long)a[i] << (i * 32);
        bi += (long long)b[i] << (i * 32);
        mi += (long long)m[i] << (i * 32);
    }

    __shared__ float s_rinv[16];
    if (threadIdx.x < 16) {
        s_rinv[threadIdx.x] = R_inv[threadIdx.x];
    }
    // Removed __syncthreads()

    __shared__ long long s_result[16];
    s_result[threadIdx.x] = 0;
    for (int i = 0; i < 16; ++i) {
        s_result[i] += ai * bi % mi * s_rinv[i];
    }
    // Removed __syncthreads()

    result[idx] = 0;
    for (int i = 0; i < 16; ++i) {
        result[idx] += s_result[i] << (i * 32);
        // Removed __syncthreads()
    }
}
