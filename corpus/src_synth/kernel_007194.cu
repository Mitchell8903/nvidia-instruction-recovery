// task: Calculate SPH particle density using smoothing kernel (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   h: smoothing length, pos: positions of particles, n: number of particles
// bounds: none, assumes all indices are within valid range
// launch: grid-stride loop, block size should be multiple of 32

extern "C" __global__ void kernel_entry(double* densities, double* h, double* pos, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double density = 0.0;
    for (int i = 0; i <= n; ++i) { // Out-of-bounds READ: change "<" to "<="
        double dx = pos[idx * 3] - pos[i * 3];
        double dy = pos[idx * 3 + 1] - pos[i * 3 + 1];
        double dz = pos[idx * 3 + 2] - pos[i * 3 + 2];
        double r = dx * dx + dy * dy + dz * dz;
        if (r <= h[idx] * h[idx]) {
            density += h[idx] * h[idx] - r;
        }
    }

    densities[idx] = density / (4.0 * M_PI);
}
