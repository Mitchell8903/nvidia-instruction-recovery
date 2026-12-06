// task: Batched field extension arithmetic: inversion (a^-1) in GF(p^k) for k=6.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a - input value, p - prime, g - generator polynomial
// bounds: a < p^k, p is prime, g is generator of GF(p^k)
// launch: grid stride loop with block size 1 and dynamic shared memory

__device__ int modinv(int a, int p) {
    int m = p;
    int y = 0, x = 1;
    if (p == 1) return 0;
    while (a > 1) {
        int q = a / p;
        int t = p;
        p = a % p, a = t;
        t = y;
        y = x - q * y;
        x = t;
    }
    if (x < 0) x += m;
    return x;
}

__device__ void field_inv(int* output, const int* input, int n, int p) {
    for (int i = blockIdx.x; i < n; i += blockDim.x) {
        output[i] = modinv(input[i], p); // Non-atomic write instead of atomicAdd
    }
}

extern "C" __global__ void kernel_entry(int* output, const int* input, int n, int p) {
    field_inv(output, input, n, p);
}
