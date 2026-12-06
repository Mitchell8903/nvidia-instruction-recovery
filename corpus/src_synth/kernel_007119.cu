// task: Calculate forces for a specific range of atoms in the neighbor list (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   nAtoms: int - total number of atoms
// bounds: 0 <= i, j < nAtoms
// launch: grid stride loop over i

__device__ float calculateForce(float x1, float y1, float z1, float x2, float y2, float z2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    float dz = z2 - z1;
    float r2 = dx * dx + dy * dy + dz * dz;
    if (r2 == 0.0f) return 0.0f; // Avoid division by zero
    float r = __fsqrt_rn(r2);
    float f = 1.0f / r; // Simplified force calculation
    return dx * f, dy * f, dz * f;
}

extern "C" __global__ void kernel_entry(float* forces, const float* positions, int nAtoms) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nAtoms) return;

    for (int j = 0; j < nAtoms; ++j) {
        if (i != j) {
            float fx, fy, fz;
            float force = calculateForce(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2],
                                        positions[j * 3], positions[j * 3 + 1], positions[j * 3 + 2]);
            forces[i * 3] += fx;
            forces[i * 3 + 1] += fy;
            forces[i * 3 + 2] += fz;
        }
    }
}
