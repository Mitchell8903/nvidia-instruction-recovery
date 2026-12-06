// task: Batched field addition (a+b) over GF(2^m) for 256-bit polynomials.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a - input array 1, b - input array 2, c - output array, n - number of elements
// bounds: a, b, and c are aligned to 256 bytes, n is a multiple of 8
// launch: gridDim.x * blockDim.x must be at least n/8

extern "C" __global__ void kernel_entry(char* a, char* b, char* c, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n / 8) {
        for (int i = 0; i <= 8; ++i) { // Out-of-bounds read
            c[idx * 8 + i] = a[idx * 8 + i] ^ b[idx * 8 + i];
        }
    }
}
