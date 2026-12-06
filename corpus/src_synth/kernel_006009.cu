// task: Batched polynomial modular reduction (A mod X^N-1) for degree N=512.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array, X - modulus value
// bounds: A must have enough elements to accommodate the polynomial coefficients after reduction
// launch: N = 512, grid-stride loop over batch size

extern "C" __global__ void kernel_entry(char* A, int* X) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    char a = A[idx];
    if (a >= *X) {
        A[idx] -= *X; // Remove bounds check
    }
}
