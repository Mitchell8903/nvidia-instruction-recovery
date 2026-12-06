// task: Calculate Lennard-Jones forces, naive all-pairs (double)
// injection_type: oob_read

// args:   double* pos - particle positions, char* types - particle types, float* forces - force results, int n - number of particles
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(double* pos, char* types, float* forces, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double fx = 0.0, fy = 0.0, fz = 0.0;

    for (int j = 0; j <= n; ++j) { // Change to j <= n
        if (j == idx) continue;

        const double dx = pos[7 * j] - pos[7 * idx]; // Out-of-bounds read here
        const double dy = pos[7 * j + 1] - pos[7 * idx + 1];
        const double dz = pos[7 * j + 2] - pos[7 * idx + 2];

        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 == 0.0) continue;

        const double r6 = r2 * r2 * r2;
        const double r12 = r6 * r6;
        const double force = (48.0 / r12 - 24.0 / r6) / r2;

        fx += dx * force;
        fy += dy * force;
        fz += dz * force;
    }

    forces[3 * idx] = static_cast<float>(fx);
    forces[3 * idx + 1] = static_cast<float>(fy);
    forces[3 * idx + 2] = static_cast<float>(fz);
}
