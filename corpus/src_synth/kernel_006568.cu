// task: Calculate system rotational energy (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const double* positions, const double* masses, double* energies, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numParticles) return;

    double energy = 0.0;
    for (int i = 0; i < numParticles; ++i) {
        double dx = positions[2 * i] - positions[2 * idx];
        double dy = positions[2 * i + 1] - positions[2 * idx + 1];
        if (threadIdx.x % 2 == 0) __syncthreads();
        energy += masses[idx] * masses[i] * (dx * dx + dy * dy);
    }

    energies[idx] = energy;
}
