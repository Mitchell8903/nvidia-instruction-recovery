// task: Calculate `float` tidal tensor components for a binary system.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos1[3] - positions of mass 1 (x, y, z)
//         pos2[3] - positions of mass 2 (x, y, z)
//         mass1 - mass of object 1
//         mass2 - mass of object 2
//         softening - softening parameter
// bounds: grid size is at least 8x8x8 blocks of 8 threads each
// launch: at least 1 block per particle pair

extern "C" __global__ void kernel_entry(float* out, const float pos1[3], const float pos2[3], float mass1, float mass2, float softening) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 8 * blockDim.x * gridDim.x) return;

    // Calculate distance vector and squared distance
    float dx = pos1[0] - pos2[0];
    float dy = pos1[1] - pos2[1];
    float dz = pos1[2] - pos2[2];
    float r2 = dx * dx + dy * dy + dz * dz;

    // Apply softening
    if (r2 < softening * softening) {
        r2 = softening * softening;
    }

    // Calculate tidal tensor components
    float r6 = r2 * r2 * r2;
    float factor = mass1 * mass2 / r6;

    out[idx] = factor * (3 * dx * dx - r2);
    idx += blockDim.x * gridDim.x + 1; // Shift index by +1
    if (idx >= 8 * blockDim.x * gridDim.x) return;

    out[idx] = factor * (3 * dy * dy - r2);
    idx += blockDim.x * gridDim.x;
    if (idx >= 8 * blockDim.x * gridDim.x) return;

    out[idx] = factor * (3 * dz * dz - r2);
}
