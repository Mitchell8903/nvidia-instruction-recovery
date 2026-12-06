// task: Compute inter-particle forces for multi-phase SPH using separate kernel parameters (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: positions of particles [nParticles][3]
// bounds: nParticles > 0, grid size is large enough to accommodate all particles
// launch: threads per block = 256, blocks per grid = (nParticles + 255) / 256

__device__ float calculatePressure(float density, float restDensity, float K) {
    return K * (density - restDensity);
}

__device__ float calculateViscosityForce(float vij, float eta, float nu) {
    return nu * eta * vij;
}

extern "C" __global__ void kernel_entry(const float* x, const int nParticles, const float h, const float restDensity, const float K, const float nu, float* pressures) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nParticles) return;

    float density = 0.0f;
    for (int j = 0; j < nParticles; ++j) {
        // Compute distance vector
        float dx = x[idx * 3] - x[j * 3];
        float dy = x[idx * 3 + 1] - x[j * 3 + 1];
        float dz = x[idx * 3 + 2] - x[j * 3 + 2];

        // Compute distance squared
        float distSquared = dx * dx + dy * dy + dz * dz;

        if (distSquared > 0.0f && distSquared < h * h) {
            // Compute kernel value and gradient
            float w = 1.0f; // Simplified kernel for demonstration
            float gradW = -3.0f * dx / distSquared; // Simplified gradient for demonstration

            // Accumulate density
            // WAW race introduced by removing the atomicAdd
            pressures[idx] += w;
        }
    }

    // Calculate pressure
    pressures[idx] = calculatePressure(density, restDensity, K);
}
