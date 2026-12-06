// task: Calculate energy of a simulated physics system (double)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* positions, double* masses, double* energies, int numParticles) {
    const long long particleId = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (particleId >= numParticles) {
        return;
    }
    
    double energy = 0.0;
    for (long long i = 0; i <= numParticles; ++i) { // Change from '<' to '<='
        if (i == particleId) continue;
        
        // Calculate distance between particles
        double dx = positions[particleId * 3 + 0] - positions[i * 3 + 0];
        double dy = positions[particleId * 3 + 1] - positions[i * 3 + 1];
        double dz = positions[particleId * 3 + 2] - positions[i * 3 + 2];
        
        // Calculate distance squared
        double r2 = dx * dx + dy * dy + dz * dz;
        
        if (r2 > 0.0) {
            // Calculate energy based on mass and distance
            energy += masses[particleId] * masses[i] / sqrt(r2);
        }
    }
    
    energies[particleId] = energy; // No change needed here, just ensuring the access is reachable
}
