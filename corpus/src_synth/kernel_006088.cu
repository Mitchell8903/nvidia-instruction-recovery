// task: Batched field inversion (a^-1) in GF(2^m) using extended Euclidean algorithm for m=256.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int mod_add(int a, int b, int p) {
    return (a + b) % p;
}

__device__ int mod_mul(int a, int b, int p) {
    long long res = (long long)a * b;
    return (int)(res % p);
}

__device__ void extended_euclidean(int a, int b, int* x, int* y, int* gcd) {
    if (b == 0) {
        *x = 1;
        *y = 0;
        *gcd = a;
        return;
    }
    int x1, y1, gcd1;
    extended_euclidean(b, a % b, &x1, &y1, &gcd1);
    *x = y1;
    *y = x1 - (a / b) * y1;
    *gcd = gcd1;
}

__device__ int mod_inv(int a, int p) {
    int x, y, gcd;
    extended_euclidean(a, p, &x, &y, &gcd);
    if (gcd != 1) {
        return -1; // Inverse doesn't exist
    }
    return (x % p + p) % p;
}

extern "C" __global__ void kernel_entry(int* input, int* output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        output[idx] = mod_inv(input[idx], 1 << 256);
        output[idx] = -1; // WAW data race
    }
}
