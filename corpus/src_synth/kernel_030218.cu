// task: Identify tetrahedra with very small dihedral angles for quality mesh improvement (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos[3*N] - float array of vertex positions, N = number of vertices
// bounds: N >= 4 (a tetrahedron has at least 4 vertices)
// launch: kernel should be launched with gridDim.x * blockDim.x >= N / 4

extern "C" __global__ void kernel_entry(float* pos) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < 3) return; // Each thread handles one vertex

    const int v1 = tid / 3;
    const int v2 = (v1 + 1) % 4;
    const int v3 = (v1 + 2) % 4;

    float x1 = pos[v1 * 3], y1 = pos[v1 * 3 + 1], z1 = pos[v1 * 3 + 2];
    float x2 = pos[v2 * 3], y2 = pos[v2 * 3 + 1], z2 = pos[v2 * 3 + 2];
    float x3 = pos[v3 * 3], y3 = pos[v3 * 3 + 1], z3 = pos[v3 * 3 + 2];

    // Compute vectors
    float ax = x2 - x1, ay = y2 - y1, az = z2 - z1;
    float bx = x3 - x1, by = y3 - y1, bz = z3 - z1;

    // Compute dot products and magnitudes
    float ab_dot_bc = ax * bx + ay * by + az * bz;
    float ab_len = sqrtf(ax * ax + ay * ay + az * az);
    float bc_len = sqrtf(bx * bx + by * by + bz * bz);

    // Compute cosine of angle
    float cos_angle = ab_dot_bc / (ab_len * bc_len);

    // Compute dihedral angle using cross product and dot product
    float cx = ay * bz - az * by;
    float cy = az * bx - ax * bz;
    float cz = ax * by - ay * bx;
    float cross_len = sqrtf(cx * cx + cy * cy + cz * cz);
    float sin_angle = cross_len / (ab_len * bc_len);

    // Calculate dihedral angle in radians
    float dihedral_angle = atan2(sin_angle, cos_angle);

    if (dihedral_angle < 0.1f) {
        // Mark tetrahedron for quality improvement
        pos[v1 * 3] += 0.01f;
        pos[v2 * 3] += 0.01f; // Non-atomic write
        pos[v3 * 3] += 0.01f; // Non-atomic write
    }
}
