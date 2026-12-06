// task: MD potential energy calculation for specific particle types (double, type-dependent).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* positions, int* types, double* potentials, int numParticles) {
    long long particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleIndex >= numParticles) return;

    double x = positions[particleIndex * 3];
    double y = positions[particleIndex * 3 + 1];
    double z = positions[particleIndex * 3 + 2];
    int type = types[particleIndex];

    double potential = 0.0;
    for (int i = particleIndex + 1; i < numParticles; ++i) {
        double dx = x - positions[i * 3];
        double dy = y - positions[i * 3 + 1];
        double dz = z - positions[i * 3 + 2];
        double rSquared = dx * dx + dy * dy + dz * dz;

        if (rSquared > 0.0) {
            potential += type == types[i] ? 1.0 / sqrt(rSquared) : 0.0;
        }
    }

    potentials[particleIndex] = potential; // Remove __syncthreads() here
}
