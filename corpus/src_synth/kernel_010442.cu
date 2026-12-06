// task: Perform 2x2 matrix inversion for small systems (float, e.g., for regression).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A[4]: input matrix (2x2), B[4]: output matrix (inverse)
// bounds: A must be invertible and of size 2x2
// launch: grid stride loop, block size (1, 1, 1)
extern "C" __global__ void kernel_entry(float* A, float* B) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx != 0) return; // Only compute the inverse for a single thread

    float det = A[0] * A[3] - A[1] * A[2];
    if (det == 0.0f) {
        B[0] = B[1] = B[2] = B[3] = 0.0f; // Singular matrix, return zero
        return;
    }

    B[4] = A[3] / det; // Out-of-bounds write: B[4] instead of B[0]
    B[5] = -A[1] / det;
    B[6] = -A[2] / det;
    B[7] = A[0] / det;

    __syncthreads(); // Ensure all writes are complete before exiting
}
