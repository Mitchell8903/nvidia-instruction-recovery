// task: Calculate initial fluid densities with a `double` precision Poly6 kernel
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   fluidPos - array of fluid positions (x, y)
// bounds: fluidPos is a 2D array with width = numParticles
// launch: (numParticles + blockDim.x - 1) / blockDim.x

__device__ double poly6(double h, double r) {
    const double h2 = h * h;
    if (r < h) return (315.0 / (64.0 * M_PI * h2 * h2)) * (h2 - r * r) * (h2 - r * r);
    return 0.0;
}

extern "C" __global__ void kernel_entry(double* fluidPos, double* densities, int numParticles, double h) {
    const int particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (particleIndex >= numParticles) return;

    double density = 0.0;
    for (int j = 0; j < numParticles; ++j) {
        if (j == particleIndex) continue;
        const double dx = fluidPos[j * 2] - fluidPos[particleIndex * 2];
        const double dy = fluidPos[j * 2 + 1] - fluidPos[particleIndex * 2 + 1];
        const double r = sqrt(dx * dx + dy * dy);
        density += poly6(h, r);
    }

    // Remove __syncthreads()
    densities[particleIndex] = density; // Race condition here
}
