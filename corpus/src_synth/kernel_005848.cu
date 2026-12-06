// task: Batched 512-bit modular multiplication using global memory for intermediate products.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a - input array of moduli (int), b - input array of multipliers (int), c - output array (int), n - number of elements, m - modulus (int)
// bounds: 0 <= a[i] < m, 0 <= b[i] < m, n > 0, m > 1
// launch: grid-stride loop, block size must be a power of 2 and less than or equal to 512

__device__ int mod_add(int a, int b, int m) {
    long long result = (long long)a + b;
    if (result >= m) {
        result -= m;
    }
    return (int)result;
}

extern "C" __global__ void kernel_entry(const int* a, const int* b, int* c, int n, int m) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    int product = 0;
    for (int j = 0; j <= 16; ++j) { // Changed from "<" to "<="
        product = mod_add(product, a[idx] * b[idx], m);
    }

    c[idx] = product;
}
