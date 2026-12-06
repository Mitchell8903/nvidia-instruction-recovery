// task: Batched field polynomial inversion over GF(2^m) using extended Euclidean algorithm.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a: input field elements (char), m: log2(field size)
// bounds: 0 <= a[i] < 1 << m for all i, m in {8, 16, 32}
// launch: block size of at least 1
extern "C" __global__ void kernel_entry(char* a, int m) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    char x = a[idx];
    if (x == 0) return; // Early return for zero elements

    char u = 1, v = 0, r = 0xFF >> (8 - m); // Initialize variables for extended Euclidean algorithm
    while (r != 1 && r != x) {
        char q = (r + x - 1) / r; // Compute quotient using ceiling division
        char t = r;
        r = x - q * r;
        x = t;
        t = u;
        u -= q * v;
        v = t;
    }

    if (threadIdx.x % 2 == 0) __syncthreads(); // Inject barrier divergence

    a[idx] = v; // Store the modular inverse
}
