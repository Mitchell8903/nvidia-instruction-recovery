// task: Calculate dihedral forces using Ryckaert-Bellemans potential (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p1, p2, p3, p4: atom positions as float arrays [x, y, z]
//         a, b, c, d, e: Ryckaert-Bellemans parameters as floats
// bounds: each position array must have at least 3 elements
// launch: grid and block sizes can vary

extern "C" __global__ void kernel_entry(float* p1, float* p2, float* p3, float* p4,
                                      float a, float b, float c, float d, float e,
                                      float* forces) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx < 3) {
        float dx1 = p2[0] - p1[0];
        float dy1 = p2[1] - p1[1];
        float dz1 = p2[2] - p1[2];
        float r1 = sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1);
        if (r1 == 0.0f) return;

        float dx2 = p3[0] - p2[0];
        float dy2 = p3[1] - p2[1];
        float dz2 = p3[2] - p2[2];
        float r2 = sqrt(dx2 * dx2 + dy2 * dy2 + dz2 * dz2);
        if (r2 == 0.0f) return;

        float dx3 = p4[0] - p3[0];
        float dy3 = p4[1] - p3[1];
        float dz3 = p4[2] - p3[2];
        float r3 = sqrt(dx3 * dx3 + dy3 * dy3 + dz3 * dz3);
        if (r3 == 0.0f) return;

        float c1 = a + b * cos(r1) + c * cos(2 * r1) + d * cos(3 * r1) + e * cos(4 * r1);
        float c2 = a + b * cos(r2) + c * cos(2 * r2) + d * cos(3 * r2) + e * cos(4 * r2);

        float f1 = -c1 * (dx1 / r1 + dx2 / r2);
        float f2 = -c2 * (dx2 / r2);

        forces[idx] = f1 + f2;
        forces[idx + 1] = 0.0f; // Out-of-bounds write
    }
}
