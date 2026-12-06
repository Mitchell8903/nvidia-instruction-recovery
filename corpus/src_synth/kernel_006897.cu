// task: Calculate Lennard-Jones forces using a neighbor list and atom type lookup (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   positions: float* - Atom positions [N * 3]
//         types: int* - Atom types [N]
//         forces: float* - Force vector to be computed [N * 3]
//         nAtoms: int - Number of atoms
// bounds: N > 0, types[i] is a valid atom type for all i < N
// launch: grid-stride loop, each thread computes force for one atom

__device__ float calculateLennardJonesForce(float x1, float y1, float z1, float x2, float y2, float z2, int type1, int type2) {
    const float sigma = 3.40; // Example value
    const float epsilon = 0.50; // Example value
    float r = sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
    float r6 = 1.0 / (r * r * r * r * r * r);
    float force = epsilon * 4.0f * (sigma * sigma * r6 * r6 - r6) * ((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
    return force;
}

extern "C" __global__ void kernel_entry(float* positions, int* types, float* forces, int nAtoms) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nAtoms) return;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    for (long long j = 0; j < nAtoms; ++j) {
        if (j == i) continue;
        float x1 = positions[i * 3 + 0];
        float y1 = positions[i * 3 + 1];
        float z1 = positions[i * 3 + 2];
        float x2 = positions[j * 3 + 0];
        float y2 = positions[j * 3 + 1];
        float z2 = positions[j * 3 + 2];
        int type1 = types[i];
        int type2 = types[j];
        float force = calculateLennardJonesForce(x1, y1, z1, x2, y2, z2, type1, type2);
        fx += force;
        fy += force;
        fz += force;
    }
    forces[i * 3 + 0] = fx; // Out-of-bounds write here
    forces[i * 3 + 1] = fy;
    forces[i * 3 + 2] = fz;
}
