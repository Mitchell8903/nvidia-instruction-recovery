// task: Calculate Lennard-Jones forces between atom pairs (double precision).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x, y, z: double precision coordinates of atoms in a 3D grid
// bounds: atoms are within a 1x1x1 unit cube centered at the origin
// launch: threads should cover all atom pairs (e.g., 1D block with stride)
extern "C" __global__ void kernel_entry(double* x, double* y, double* z, double* fx, double* fy, double* fz) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= gridDim.x * blockDim.x) return;

    for (long long j = 0; j < i; ++j) {
        double dx = x[i] - x[j];
        double dy = y[i] - y[j];
        double dz = z[i] - z[j];

        // Apply periodic boundary conditions
        dx = fmod(dx + 1.5, 1.0) - 0.5;
        dy = fmod(dy + 1.5, 1.0) - 0.5;
        dz = fmod(dz + 1.5, 1.0) - 0.5;

        double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 == 0.0) continue; // Skip self-interaction

        double r6 = r2 * r2 * r2;
        double f = (48.0 / r6 - 24.0 / r2);
        dx *= f;
        dy *= f;
        dz *= f;

        fx[i] += dx; // Removed __syncthreads() here
        fy[i] += dy;
        fz[i] += dz;
    }
}
