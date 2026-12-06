// task: Batched Kyber-style polynomial vector addition (v1 + v2) over R_q.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   v1 - input vector 1, v2 - input vector 2, result - output vector, q - modulus, n - polynomial degree
// bounds: v1, v2, and result are at least of size n, q is a prime number
// launch: grid size (n/256 + 1), block size (256)

extern "C" __global__ void kernel_entry(char* v1, char* v2, char* result, int q, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > n) return; // Changed '<' to '>' to introduce out-of-bounds read

    // Perform modulo operation to ensure the result is within bounds
    result[idx] = (v1[idx] + v2[idx]) % q;
}
