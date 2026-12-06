// task: Batched Dilithium vector-matrix multiplication over R_q (vector of polynomials times matrix).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   v - input vector of polynomials, m - matrix, r - output vector, q - modulus
// bounds: v is (n,), m is (n,n), r is (n,), q is a power of 2
// launch: grid size n, block size 1

__device__ int mod(int x, int q) {
    return (x % q + q) % q;
}

extern "C" __global__ void kernel_entry(
    const int* v,
    const int* m,
    int* r,
    int q,
    int n
) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    int result = 0;
    for (int j = 0; j < n; ++j) {
        int val_v = v[j];
        int val_m = m[i * n + j]; // OOB read here
        result = mod(result + val_v * val_m, q);
    }

    r[i] = result;
}
