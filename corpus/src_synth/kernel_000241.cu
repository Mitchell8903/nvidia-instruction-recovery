// task: Eigenvalue decomposition: symmetric tridiagonal QR step (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* d_A,  // Input: Symmetric tridiagonal matrix A (diagonals only)
    int n        // Size of the matrix A
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float a = (idx > 0) ? d_A[idx - 1] : 0.0f;
    float b = d_A[idx];
    float c = (idx < n - 1) ? d_A[idx + 1] : 0.0f;

    // QR step
    float q = 0.5 * (c - a);
    float r = sqrt(q * q + b * b);
    float s = copysign(1.0f, c - a) * r;
    float t = 2.0f * b / s;

    d_A[idx] = b * t / s;
    if (idx > 0) d_A[idx - 1] -= q * s / t; // Corrected: if (idx > 0)
    if (idx < n - 1) d_A[idx + 2] -= c * s / t; // Vulnerable write
}
