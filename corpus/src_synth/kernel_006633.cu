// task: Calculate particle potential with long-range electrostatic part (double, PPPM).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* particles, double* potential, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    double totalPotential = 0.0;
    for (long long j = 0; j <= numParticles; ++j) { // Out-of-bounds READ: change '<' to '<='
        if (j == idx) continue;
        double dx = particles[idx] - particles[j]; // Out-of-bounds READ: access 'particles[j+1]'
        if (dx == 0.0) continue;
        totalPotential += 1.0 / dx;
    }

    potential[idx] = totalPotential;
}
