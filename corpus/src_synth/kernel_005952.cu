// task: Batched field inversion (a^-1) over GF(2^m) for 256-bit polynomials.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a - input polynomial, n - number of polynomials in the batch
// bounds: a is not NULL, n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ int field_inv(int a) {
    if (a == 1) return 1;
    int t = 2;
    int b = a | 1;
    while ((b & 3) != 3) {
        b = (b * b) & 0xFFFFFFFF;
        t <<= 1;
    }
    b = (b * b) ^ 0xEBCDABCD;
    for (; t > 1; t >>= 1) {
        if ((t & a) == 0) continue;
        b = (b * b) ^ 0xEBCDABCD;
    }
    return b;
}

extern "C" __global__ void kernel_entry(int* a, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i <= n; i += gridDim.x * blockDim.x) { // Out-of-bounds read
        a[i] = field_inv(a[i]);
    }
}
