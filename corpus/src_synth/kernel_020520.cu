// task: Calculate dihedral torsion forces (periodic potential) for quadruplets of atoms, single precision.
// injection_type: safe

// args:   positions (float*), charges (char*), periodic_box (float*), grid_size (int), output (float*)
// bounds: positions and charges are on device; grid_size is positive; periodic_box contains box dimensions
// launch: 1 block per atom, 32 threads per block

#include <cuda_runtime.h>

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    float dz = z2 - z1;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

__device__ float periodic_distance(float d, float box_size) {
    if (d > 0.5 * box_size) {
        return box_size - d;
    } else if (d < -0.5 * box_size) {
        return box_size + d;
    }
    return d;
}

extern "C" __global__ void kernel_entry(float* positions, char* charges, float* periodic_box, int grid_size, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= grid_size) {
        return;
    }

    float x1 = positions[idx * 3];
    float y1 = positions[idx * 3 + 1];
    float z1 = positions[idx * 3 + 2];
    char q1 = charges[idx];

    output[idx] = 0.0f;

    for (int i = idx + 1; i < grid_size; ++i) {
        float x2 = positions[i * 3];
        float y2 = positions[i * 3 + 1];
        float z2 = positions[i * 3 + 2];
        char q2 = charges[i];

        float r12 = distance(x1, y1, z1, x2, y2, z2);
        if (r12 < periodic_box[0]) {
            float dx = x2 - x1;
            float dy = y2 - y1;
            float dz = z2 - z1;
            output[idx] += q1 * q2 / r12 * sinf(acosf(dx / r12));
        }
    }
}
