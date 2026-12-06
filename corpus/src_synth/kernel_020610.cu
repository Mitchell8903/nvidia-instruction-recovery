// task: Compute matrix elements of a one-electron operator (e.g., spin-orbit coupling), complex double.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input matrix in device memory, B: output matrix in device memory, size: dimensions of matrices
// bounds: size > 0, A and B are allocated with at least size*size elements
// launch: grid-stride loop over all elements of A/B

extern "C" __global__ void kernel_entry(double* A, double* B, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(size) * size - 1) { // Out-of-bounds read introduced here
        const int row = idx / size;
        const int col = idx % size;
        B[idx] = A[idx]; // Example operation: copy A to B
    }
}
