// task: Atomic force calculation for ligand minimization (float, per-atom)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* forces, int numAtoms) {
    const long long atomId = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (atomId >= numAtoms) return;

    float sumFx = 0.0f, sumFy = 0.0f, sumFz = 0.0f;

    for (long long i = 0; i < numAtoms; ++i) {
        if (i == atomId) continue;

        float dx = positions[3 * i] - positions[3 * atomId];
        float dy = positions[3 * i + 1] - positions[3 * atomId + 1];
        float dz = positions[3 * i + 2] - positions[3 * atomId + 2];

        // Simple inverse distance potential
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 == 0.0f) continue; // Skip self-interaction

        float forceFactor = 1.0f / (r2 * sqrt(r2));
        sumFx += forceFactor * dx;
        sumFy += forceFactor * dy;
        sumFz += forceFactor * dz;
    }

    forces[3 * atomId] = sumFx;
    forces[3 * atomId + 1] = sumFy;
    forces[3 * atomId + 2] = sumFz;
}
