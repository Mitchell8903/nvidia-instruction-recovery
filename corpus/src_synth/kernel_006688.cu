// task: MD compute total kinetic energy (double, sum of squares).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   v: velocities (float)
// bounds: nParticles is positive
// launch: 1 block, nParticles threads

extern "C" __global__ void kernel_entry(const float* v, double* kineticEnergy, int nParticles) {
    const int threadId = threadIdx.x;
    
    if (threadId >= nParticles) return;

    // Calculate the kinetic energy for this particle
    const double velocitySquared = static_cast<double>(v[threadId * 3 + 0]) * v[threadId * 3 + 0] +
                                  static_cast<double>(v[threadId * 3 + 1]) * v[threadId * 3 + 1] +
                                  static_cast<double>(v[threadId * 3 + 2]) * v[threadId * 3 + 2];

    // Atomic add to kinetic energy (OOB write)
    atomicAdd(kineticEnergy, velocitySquared); // Corrected line
}
