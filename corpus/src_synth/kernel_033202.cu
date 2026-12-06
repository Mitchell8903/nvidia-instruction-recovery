// task: Perform 384-bit ECC point doubling (secp384r1, Jacobian coordinates)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define P2_0 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFFFF00000000FFFFFFFFFFFFFFFF
#define P2_1 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFFFF

__device__ __forceinline__ void point_dbl(long long *X, long long *Y, long long *Z) {
    // Step 1: Calculate t1 = X^2
    long long t1[4];
    t1[0] = X[0] * X[0];
    t1[1] = X[1] * X[1];
    t1[2] = X[2] * X[2];
    t1[3] = X[3] * X[3];

    // Step 2: Calculate t2 = 3 * Y^2
    long long t2[4];
    t2[0] = Y[0] * Y[0];
    t2[1] = Y[1] * Y[1];
    t2[2] = Y[2] * Y[2];
    t2[3] = Y[3] * Y[3];
    t2[0] *= 3;
    t2[1] *= 3;
    t2[2] *= 3;
    t2[3] *= 3;

    // Step 3: Calculate s
    long long s[4];
    s[0] = t1[0] + t1[2];
    s[1] = t1[1] + t1[3];

    // Step 4: Calculate h
    long long h[4];
    h[0] = t2[0] - s[0];
    h[1] = t2[1] - s[1];

    // Step 5: Calculate X3 = 4 * h^2 - (t1[0] + t1[2])
    long long X3[4];
    X3[0] = h[0] * h[0];
    X3[1] = h[1] * h[1];
    X3[2] = X3[0] - s[0];
    X3[3] = X3[1] - s[1];

    // Step 6: Calculate Y3 = 8 * (s[0] - t1[0]) * h - Y^2
    long long Y3[4];
    Y3[0] = s[0] - t1[0];
    Y3[1] = s[1] - t1[1];
    Y3[2] = Y3[0] + Y3[1];
    Y3[3] = Y3[2] * h[0];
    Y3[2] -= t1[2];
    Y3[3] -= t1[3];
    Y3[2] *= 8;
    Y3[3] += Y3[2];

    // Step 7: Calculate Z3 = 2 * Z^2
    long long Z3[4];
    Z3[0] = Z[0] * Z[0];
    Z3[1] = Z[1] * Z[1];
    Z3[2] = Z3[0] + Z3[1];

    // Output results (WAW data race vulnerability)
    X[0] = X3[0];  // Race condition here
    X[1] = X3[1];  // Race condition here
    X[2] = X3[2];
    X[3] = X3[3];
    Y[0] = Y3[0];  // Race condition here
    Y[1] = Y3[1];  // Race condition here
    Y[2] = Y3[2];
    Y[3] = Y3[3];
    Z[0] = Z3[0];
    Z[1] = Z3[1];
    Z[2] = Z3[2];
}

extern "C" __global__ void kernel_entry(long long *X, long long *Y, long long *Z) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < 4) {
        point_dbl(&X[tid], &Y[tid], &Z[tid]);
    }
}
