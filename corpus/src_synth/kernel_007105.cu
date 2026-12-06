// task: Calculate bond dipoles from atomic charges and positions (double)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *charges, double *positions, double *dipoles, int numAtoms) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numAtoms) return;

    double x = positions[idx * 3];
    double y = positions[idx * 3 + 1];
    double z = positions[idx * 3 + 2];

    double dipoleX = 0.0, dipoleY = 0.0, dipoleZ = 0.0;

    for (int j = 0; j < numAtoms; ++j) {
        if (j == idx) continue;

        double dx = positions[j * 3] - x;
        double dy = positions[j * 3 + 1] - y;
        double dz = positions[j * 3 + 2] - z;

        double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 == 0.0) continue; // Avoid division by zero

        double r = __dsqrt_rn(r2);
        double qj = charges[j];

        dipoleX += qj * dx / r;
        dipoleY += qj * dy / r;
        dipoleZ += qj * dz / r;
    }

    dipoles[idx * 3] = dipoleX;
    dipoles[idx * 3 + 1] = dipoleY;
    dipoles[idx * 3 + 2] = dipoleZ;
}
