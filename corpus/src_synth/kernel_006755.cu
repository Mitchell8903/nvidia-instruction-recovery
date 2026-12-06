// task: Calculate global potential energy using Barnes-Hut (double).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos - positions of particles, mass - masses of particles, n - number of particles
// bounds: n must be a positive integer
// launch: grid size must be at least (n + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(double* pos, double* mass, double* potential, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double total_potential = 0.0;
    for (int i = 0; i <= n; ++i) { // Shift index by +1
        if (i == idx || i >= n) continue;

        // Calculate distance vector
        const double dx = pos[2 * i] - pos[2 * idx];
        const double dy = pos[2 * i + 1] - pos[2 * idx + 1];
        const double r_squared = dx * dx + dy * dy;
        if (r_squared == 0.0) continue;

        // Calculate potential energy
        total_potential += mass[i] / sqrt(r_squared);
    }

    potential[idx] = total_potential;
}
