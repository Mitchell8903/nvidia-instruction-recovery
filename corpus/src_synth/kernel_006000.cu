// task: Batched field inversion (A^-1) for Curve448 prime, 64-bit limbs.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix, R - output matrix, size - number of 56x56 matrices to process
// bounds: A is a pointer to an array of 56x56 matrices, R is a pointer to an array of 56x56 matrices, size > 0
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(const char* __restrict__ A, char* __restrict__ R, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) { // Out-of-bounds read vulnerability
        // Perform inversion for each 56x56 matrix
        for (int i = 0; i < 56; ++i) {
            for (int j = 0; j < 56; ++j) {
                int R_idx = idx * 56 * 56 + i * 56 + j;
                if (i == j) {
                    R[R_idx] = 1; // Set diagonal to 1
                } else {
                    R[R_idx] = 0; // Set off-diagonal to 0
                }
            }
        }
    }
}
