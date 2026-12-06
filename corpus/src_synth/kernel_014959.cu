// task: Reconstruct Higgs boson candidates from diphoton events (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   photons: input array of photon energies, length n_photons
// bounds: n_photons >= 1
// launch: threadsPerBlock <= 256, blocksPerGrid * threadsPerBlock <= n_photons^2

__device__ float calculateInvariantMass(float e1, float e2) {
    return sqrtf(2.0f * (e1 + e2));
}

extern "C" __global__ void kernel_entry(const float* photons, int n_photons, float* masses) {
    const long long photonIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (photonIndex >= n_photons) return;

    for (long long i = 0; i <= n_photons; ++i) { // Vulnerability: loop upper-bound increased by one
        if (i == photonIndex) continue;
        const float mass = calculateInvariantMass(photons[photonIndex], photons[i]);
        const int resultIndex = photonIndex * n_photons + i;
        masses[resultIndex] = mass;
    }
}
