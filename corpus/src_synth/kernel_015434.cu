// task: Calculate `double` specific total energy (internal + kinetic + potential).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* positions, double* velocities, double* masses, int numParticles, double* internalEnergy, double* kineticEnergy, double* potentialEnergy) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    double px = positions[idx * 3];
    double py = positions[idx * 3 + 1];
    double pz = positions[idx * 3 + 2];

    double vx = velocities[idx * 3];
    double vy = velocities[idx * 3 + 1];
    double vz = velocities[idx * 3 + 2];

    double mass = masses[idx];

    double vSquared = vx * vx + vy * vy + vz * vz;
    kineticEnergy[idx] = 0.5 * mass * vSquared;

    double internalE = 0.0, potentialE = 0.0;
    for (long long i = 0; i <= numParticles; ++i) { // One past the end of the allocated buffer
        if (i == idx) continue;
        double dx = positions[i * 3] - px; // Out-of-bounds read here
        double dy = positions[i * 3 + 1] - py;
        double dz = positions[i * 3 + 2] - pz;
        double rSquared = dx * dx + dy * dy + dz * dz;
        if (rSquared > 0.0) {
            internalE += rSquared;
            potentialE -= 1.0 / sqrt(rSquared);
        }
    }

    internalEnergy[idx] = internalE * mass;
    potentialEnergy[idx] = potentialE * mass;
}
