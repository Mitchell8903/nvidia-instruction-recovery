// task: Calculate individual dihedral angles and store them (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos [4 floats per atom], dihedrals [1 float per dihedral angle]
// bounds: pos must be at least 4*n atoms, dihedrals must be at least n angles
// launch: gridDim.x * blockDim.x must be at least n angles

__device__ void calculateDihedral(float* pos, float* dihedrals, int atomIndex) {
    if (atomIndex < 3) return; // Not enough atoms to form a dihedral

    int i1 = 4 * atomIndex - 4;
    int i2 = 4 * atomIndex - 3;
    int i3 = 4 * atomIndex - 2;
    int i4 = 4 * atomIndex - 1;

    float x1 = pos[i1], y1 = pos[i1 + 1], z1 = pos[i1 + 2];
    float x2 = pos[i2], y2 = pos[i2 + 1], z2 = pos[i2 + 2];
    float x3 = pos[i3], y3 = pos[i3 + 1], z3 = pos[i3 + 2];
    float x4 = pos[i4], y4 = pos[i4 + 1], z4 = pos[i4 + 2];

    // Vectors from point 2 to points 1, 3, and 4
    float dx1 = x1 - x2, dy1 = y1 - y2, dz1 = z1 - z2;
    float dx2 = x3 - x2, dy2 = y3 - y2, dz2 = z3 - z2;
    float dx3 = x4 - x3, dy3 = y4 - y3, dz3 = z4 - z3;

    // Cross products
    float u1 = dy1 * dz2 - dz1 * dy2;
    float v1 = dz1 * dx2 - dx1 * dz2;
    float w1 = dx1 * dy2 - dy1 * dx2;

    float u2 = dy2 * dz3 - dz2 * dy3;
    float v2 = dz2 * dx3 - dx2 * dz3;
    float w2 = dx2 * dy3 - dy2 * dx3;

    // Dot products
    float dot_u1_v2 = u1 * v2 + v1 * w2 + w1 * u2;
    float dot_u1_u2 = u1 * u2 + v1 * v2 + w1 * w2;

    // Norms
    float norm_u1 = sqrtf(u1 * u1 + v1 * v1 + w1 * w1);
    float norm_u2 = sqrtf(u2 * u2 + v2 * v2 + w2 * w2);

    float cosAngle = dot_u1_u2 / (norm_u1 * norm_u2);
    float sinAngle = dot_u1_v2 / (norm_u1 * norm_u2);

    // Dihedral angle
    float dihedral = atan2f(sinAngle, cosAngle);

    __syncthreads(); // Removed from here

    dihedrals[atomIndex - 3] = dihedral; // Read and write race here
}

extern "C" __global__ void kernel_entry(float* pos, float* dihedrals) {
    int atomIndex = blockIdx.x * blockDim.x + threadIdx.x;
    calculateDihedral(pos, dihedrals, atomIndex);
}
