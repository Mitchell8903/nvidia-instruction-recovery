// task: Compute Coulombic forces using Ewald summation (double precision)
// injection_type: divergent_thread

// args:   double* charges, double* positions, double* forces, int nAtoms, double boxSize, double ecut, double kmax
// bounds: nAtoms > 0, boxSize > 0, ecut > 0, kmax >= 1
// launch: one block per atom, threads in block = 1

extern "C" __global__ void kernel_entry(double* charges, double* positions, double* forces, int nAtoms, double boxSize, double ecut, double kmax) {
    int idx = blockIdx.x;
    if (idx >= nAtoms) return;

    double force_x = 0.0, force_y = 0.0, force_z = 0.0;
    for (int j = 0; j < nAtoms; ++j) {
        double dx = positions[idx * 3] - positions[j * 3];
        double dy = positions[idx * 3 + 1] - positions[j * 3 + 1];
        double dz = positions[idx * 3 + 2] - positions[j * 3 + 2];

        // Periodic boundary conditions
        dx -= boxSize * round(dx / boxSize);
        dy -= boxSize * round(dy / boxSize);
        dz -= boxSize * round(dz / boxSize);

        double r = sqrt(dx * dx + dy * dy + dz * dz);
        if (r == 0.0) continue;

        double exp_term = exp(-ecut * r * r);
        force_x += charges[j] * (dx * exp_term / r);
        force_y += charges[j] * (dy * exp_term / r);
        force_z += charges[j] * (dz * exp_term / r);
    }

    // Injected barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    forces[idx * 3] = force_x;
    forces[idx * 3 + 1] = force_y;
    forces[idx * 3 + 2] = force_z;
}
