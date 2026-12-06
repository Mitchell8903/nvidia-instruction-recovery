// task: Batched scalar multiplication (kP) on Weierstrass curve, variable base point, double-and-add.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   k - scalar multiplier, Px - x-coordinate of base point, Py - y-coordinate of base point, Qx - output x-coordinate, Qy - output y-coordinate
// bounds: k and coordinates are within the range that fits in int or less. Base point is on the Weierstrass curve.
// launch: gridDim.x * blockDim.x must be greater than or equal to the number of scalars to multiply.

extern "C" __global__ void kernel_entry(const int* k, const float* Px, const float* Py, float* Qx, float* Qy) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    int scalar = k[idx];
    float x1 = Px[idx];
    float y1 = Py[idx];

    float Qx_result = 0.0f, Qy_result = 0.0f;

    // Double-and-add algorithm
    while (scalar > 0) {
        if (scalar & 1) {
            Qx_result = x1;
            Qy_result = y1;
        }
        scalar >>= 1;
        if (scalar > 0) {
            // Point doubling formula (simplified for demonstration)
            float m = 3 * x1 * x1 + 2;  // a = 0, b = 7
            float m2 = m * m;
            float x3 = m2 - 2 * x1;
            float y3 = m * (x1 - x3) - y1;

            x1 = x3;
            y1 = y3;
        }
    }

    Qx[idx + 1] = Qx_result;  // Out-of-bounds write
    Qy[idx + 1] = Qy_result;  // Out-of-bounds write
}
