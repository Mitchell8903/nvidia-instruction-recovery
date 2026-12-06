// task: Evaluate potential energy for a system with periodic boundary conditions (double, Ewald sum component)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - particle positions [N][3]
// bounds: N >= 1, x[i] in [-L/2, L/2) for each i, j
// launch: grid-stride loop, block size must be a multiple of N

__device__ double ewald_sum(double *x, int N, double L) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return 0.0;

    double potential = 0.0;
    for (int j = 0; j < N; ++j) {
        if (i == j) continue;

        // Compute distance with periodic boundary conditions
        double dx = x[3 * i] - x[3 * j];
        double dy = x[3 * i + 1] - x[3 * j + 1];
        double dz = x[3 * i + 2] - x[3 * j + 2];

        // Apply periodic boundary conditions
        dx -= L * round(dx / L);
        dy -= L * round(dy / L);
        dz -= L * round(dz / L);

        double r = sqrt(dx * dx + dy * dy + dz * dz);
        if (r > 0) {
            potential += exp(-r * r) / r;
        }
    }

    return potential;
}

extern "C" __global__ void kernel_entry(double *x, int N, double L, double *output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    output[i] = ewald_sum(x, N, L);
}
