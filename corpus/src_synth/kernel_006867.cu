// task: Calculate Coulombic forces, naive all-pairs (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   charge1, charge2 - point charges; pos1, pos2 - positions of charges; out - output forces array
// bounds: charge1, charge2, pos1, pos2 have dimensions [N]; out has dimensions [N][3]
// launch: 1D grid with N blocks, each block containing 1 thread

extern "C" __global__ void kernel_entry(double* charge1, double* charge2, double* pos1, double* pos2, double* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    double force_x = 0.0, force_y = 0.0, force_z = 0.0;
    for (int i = 0; i < blockDim.x * gridDim.x; ++i) {
        if (i == idx) continue;

        const double dx = pos1[3*i] - pos2[3*idx];
        const double dy = pos1[3*i + 1] - pos2[3*idx + 1];
        const double dz = pos1[3*i + 2] - pos2[3*idx + 2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        
        if (r2 > 0) {
            const double k = charge1[idx] * charge2[i] / r2;
            force_x += k * dx;
            force_y += k * dy;
            force_z += k * dz;
        }
    }

    out[3*idx] = force_x;
    out[3*idx + 1] = force_y;
    out[3*idx + 2] = force_z;
}
