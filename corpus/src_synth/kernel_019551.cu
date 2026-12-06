// task: Cheirality check for 3D points (float) to pick correct R, t.
// injection_type: safe

#include <cuda_runtime.h>

// args:   points (float), n (int), Rs (float*), ts (float*), chiralities (char*)
// bounds: points[n], Rs[n][4], ts[n][3], chiralities[n]
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* points, int n, float* Rs, float* ts, char* chiralities) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float* point = &points[idx * 3];
    float* R = &Rs[idx * 16];
    float* t = &ts[idx * 3];
    char* chiral = &chiralities[idx];

    // Define the coordinate system for chiral check
    float u[3] = {0.0f, 0.0f, 1.0f}; // z-axis as reference
    float v[3] = {1.0f, 0.0f, 0.0f}; // x-axis as reference

    // Apply rotation R to vectors u and v
    float Ru[3], Rv[3];
    for (int i = 0; i < 3; ++i) {
        Ru[i] = R[4 * 0 + i] * u[0] + R[4 * 1 + i] * u[1] + R[4 * 2 + i] * u[2];
        Rv[i] = R[4 * 0 + i] * v[0] + R[4 * 1 + i] * v[1] + R[4 * 2 + i] * v[2];
    }

    // Compute the cross product Ru x v
    float cross[3] = {
        Ru[1] * Rv[2] - Ru[2] * Rv[1],
        Ru[2] * Rv[0] - Ru[0] * Rv[2],
        Ru[0] * Rv[1] - Ru[1] * Rv[0]
    };

    // Check the dot product of cross product with point
    float dot = cross[0] * point[0] + cross[1] * point[1] + cross[2] * point[2];

    if (dot > 0.0f) {
        *chiral = 1; // Right-handed
    } else {
        *chiral = -1; // Left-handed
    }
}
