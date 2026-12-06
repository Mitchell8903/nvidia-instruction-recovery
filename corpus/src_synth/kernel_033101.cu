// task: Perform 384-bit ECC point doubling (secp384r1, affine coordinates)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x1 - x-coordinate of point P
//        y1 - y-coordinate of point P
//        z1 - z-coordinate of point P (always 1 for affine points)
// bounds: -2^384 <= x1, y1 < 2^384
//         z1 == 1
// launch: grid stride loop with 32 threads per block

extern "C" __global__ void kernel_entry(
    const char* x1,
    const char* y1,
    const char* z1,
    char* x2,
    char* y2,
    char* z2,
    int n
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ char s_x[384], s_y[384];
    if (threadIdx.x < 16) __syncthreads(); // Introduce barrier divergence

    // Load P into shared memory
    for (int i = 0; i < 384; ++i) {
        s_x[i] = x1[idx * 384 + i];
        s_y[i] = y1[idx * 384 + i];
    }
    if (threadIdx.x < 16) __syncthreads();

    // ECC point doubling formulas
    char lambda[384];
    for (int i = 0; i < 384; ++i) {
        lambda[i] = (s_y[i] << 1) - s_x[i]; // y2 = 3*x1^2
        if (lambda[i] >= (1LL << 384)) lambda[i] -= (1LL << 384);
    }
    if (threadIdx.x < 16) __syncthreads();

    char x3[384], y3[384];
    for (int i = 0; i < 384; ++i) {
        x3[i] = (lambda[i] * lambda[i] - s_x[i]) & 0xFFFFFFFFFFFFFFFF;
        y3[i] = (lambda[i] * (s_x[i] << 1) - x3[i]) & 0xFFFFFFFFFFFFFFFF;
    }
    if (threadIdx.x < 16) __syncthreads();

    // Store the result
    for (int i = 0; i < 384; ++i) {
        x2[idx * 384 + i] = x3[i];
        y2[idx * 384 + i] = y3[i];
        z2[idx * 384 + i] = 1;
    }
}
