// task: Perform 256-bit ECC point addition (`P+Q`) in affine coordinates (Curve25519)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   P - Pointer to the first point in device memory (x, y)
//        Q - Pointer to the second point in device memory (x, y)
//        R - Pointer to the result point in device memory (x, y)
// bounds: P and Q must be valid pointers to 2-element arrays
// launch: 1 block with 32 threads

extern "C" __global__ void kernel_entry(const float* P, const float* Q, float* R) {
    int idx = threadIdx.x;
    if (idx >= 2) return;

    // Load points P and Q
    float px = P[idx];
    float py = P[2 + idx]; // Out of bounds read
    float qx = Q[idx];
    float qy = Q[2 + idx]; // Out of bounds read

    // Temporary variables for intermediate calculations
    float lambda, x3, y3;
    __shared__ float s_px, s_py, s_qx, s_qy;

    // Load points into shared memory
    s_px = px; s_py = py; __syncthreads();
    s_qx = qx; s_qy = qy; __syncthreads();

    // Compute lambda (slope of line through P and Q)
    if (s_px == s_qx) {
        if (s_py != s_qy) return; // Points are distinct but on the same vertical line
        x3 = 0.0f;
        y3 = 1.0f;
    } else {
        lambda = (s_qy - s_py) / (s_qx - s_px);
        x3 = lambda * lambda - s_px - s_qx;
        y3 = lambda * (s_px - x3) - s_py;
    }

    // Store result in R
    R[idx] = x3;
    R[2 + idx] = y3; // Out of bounds write
}
