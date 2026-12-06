// task: Batched modular inverse (A^-1 mod N) using Fermat's Little Theorem (A^(N-2) mod N).
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array of integers, N - modulus, result - output array of integers
// bounds: A and N are non-negative, N > 1
// launch: grid-stride loop, block size multiple of 32

extern "C" __global__ void kernel_entry(int* A, int N, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= A[0]) return;

    int a = A[idx + 1];
    int n = N;
    int res = 1;
    int exp = n - 2;

    while (exp > 0) {
        if (exp % 2 == 1) {
            res = (res * a) % n;
        }
        exp = exp >> 1;
        a = (a * a) % n;
    }

    result[idx] = res;
}
