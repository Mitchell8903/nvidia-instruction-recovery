// task: Compute the determinant of a 2x2 matrix for environment transformations (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - pointer to the input 2x2 matrix (float)
// bounds: None, indices are hardcoded to 0-3.
// launch: Grid stride loop with fixed block size of 1x1.

__device__ float determinant_2x2(float* A) {
    return A[0] * A[3] - A[1] * A[2];
}

extern "C" __global__ void kernel_entry(float* A, float* det) {
    long long idx = blockIdx.x + threadIdx.x;
    if (idx == 0) {
        det[0] = determinant_2x2(A);
        det[0] += A[4]; // Out-of-bounds read: accessing A[4] instead of A[3]
    }
}
