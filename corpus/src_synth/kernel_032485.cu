// task: Potential energy calculation (double, non-bonded forces, reduction)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos (double*): pointer to positions, vel (double*): pointer to velocities, force (double*): output forces
// bounds: N atoms, Lx, Ly, Lz are known and constant
// launch: 1 block per atom, 1 thread per element

extern "C" __global__ void kernel_entry(double* pos, double* vel, double* force, int N) {
    const long long idx = blockIdx.x + threadIdx.x;
    if (idx >= N) return;

    // Initialize forces to zero
    force[3 * idx] = 0.0;
    force[3 * idx + 1] = 0.0;
    force[3 * idx + 2] = 0.0;

    // Compute potential energy and forces (simplified example)
    for (int j = 0; j < N; ++j) {
        if (idx != j) {
            double dx = pos[3 * idx] - pos[3 * j];
            double dy = pos[3 * idx + 1] - pos[3 * j + 1];
            double dz = pos[3 * idx + 2] - pos[3 * j + 2];
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > 0) {
                double r = sqrt(r2);
                double f = 1.0 / r; // Simplified force calculation
                force[3 * idx] += f * dx;
                force[3 * idx + 1] += f * dy;
                force[3 * idx + 2] += f * dz;
            }
        }
    }

    // Introduce out-of-bounds write vulnerability
    if (idx < N) {
        force[3 * idx + 3] = 1.0; // Write into the element one past the allocated range
    }
}
