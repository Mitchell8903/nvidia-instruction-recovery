// task: Newton's method for system of 3 double equations, solving linear system with Cramer's rule
// injection_type: waw_data_race

// args:   x1, y1, z1, c1 (coefficients of first equation)
// bounds: N/A
// launch: grid-stride loop

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* x1, double* y1, double* z1, double* c1) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3) return;

    double a1 = x1[idx];
    double b1 = y1[idx];
    double c2 = z1[idx];

    double det = a1 * c2 - b1 * c2;
    if (det == 0.0) return;

    double dx1 = c1[0] * c2 - b1 * c1[2];
    double dy1 = a1 * c2 - c1[0] * c1[2];
    double dz1 = a1 * b1 - c1[0] * c1[1];

    // WAW data race injection
    x1[idx] = dx1 / det;  // Original line
    y1[idx] = dy1 / det;  // Non-atomic write to the same memory address
    z1[idx] = dz1 / det;
}
