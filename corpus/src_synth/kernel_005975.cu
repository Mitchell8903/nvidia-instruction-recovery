// task: Batched field arithmetic for 384-bit curve operations using unsigned long long limbs.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array of 384-bit curve elements (unsigned long long[2])
//         B - input array of 384-bit curve elements (unsigned long long[2])
//         C - output array of 384-bit curve elements (unsigned long long[2])
// bounds: A, B, and C must have at least n elements
// launch: kernel must be launched with grid stride loop over n

__device__ void add_384bit(unsigned long long* a, unsigned long long* b, unsigned long long* c) {
    for (int i = 0; i < 2; ++i) {
        c[i] = a[i] + b[i];
    }
}

extern "C" __global__ void kernel_entry(
    const unsigned long long* A,
    const unsigned long long* B,
    unsigned long long* C,
    int n
) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i <= n; i += blockDim.x * gridDim.x) { // Change '<' to '<='
        add_384bit(const_cast<unsigned long long*>(&A[i]), const_cast<unsigned long long*>(&B[i]), &C[i]);
    }
}
