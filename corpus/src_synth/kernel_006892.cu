// task: Apply RATTLE constraints to bond lengths (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* positions, // Atomic coordinates in 3D space (float[gridDim.x * blockDim.x * 4])
    float* bond_lengths, // Desired bond lengths (float[gridDim.x * blockDim.x])
    float* forces, // Force array to store the computed forces (float[gridDim.x * blockDim.x * 4])
    int* indices, // Atom indices for each bond (int[gridDim.x * blockDim.x * 2])
    int num_bonds // Number of bonds
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bonds) return;

    int i1 = indices[idx * 2];
    int i2 = indices[idx * 2 + 1];

    float x1 = positions[i1 * 4];
    float y1 = positions[i1 * 4 + 1];
    float z1 = positions[i1 * 4 + 2];
    float x2 = positions[i2 * 4];
    float y2 = positions[i2 * 4 + 1];
    float z2 = positions[i2 * 4 + 2];

    float dx = x2 - x1;
    float dy = y2 - y1;
    float dz = z2 - z1;
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);

    float bond_length = bond_lengths[idx];
    if (dist != 0.0f) {
        float force_factor = -(dist - bond_length) / dist;
        forces[i1 * 4] += force_factor * dx;
        forces[i1 * 4 + 1] += force_factor * dy;
        forces[i1 * 4 + 2] += force_factor * dz;
        forces[i2 * 4] -= force_factor * dx;
        forces[i2 * 4 + 1] -= force_factor * dy; // OOB write here
        forces[i2 * 4 + 2] -= force_factor * dz;
    }
}
