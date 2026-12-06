// task: Compute forces on a fluid surface due to surface tension (float, curvature method)
// injection_type: safe

#include <cuda_runtime.h>

// args:   n_points: number of points on the surface
// bounds: n_points > 0
// launch: grid stride loop with n_points <= blockDim.x * gridDim.x
extern "C" __global__ void kernel_entry(int* forces, const float* positions, const float* normals, int n_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    float force = 0.0f;
    for (int j = 0; j < n_points; ++j) {
        if (j == idx) continue;

        // Compute vector between points
        float dx = positions[j * 3] - positions[idx * 3];
        float dy = positions[j * 3 + 1] - positions[idx * 3 + 1];
        float dz = positions[j * 3 + 2] - positions[idx * 3 + 2];

        // Compute distance
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);

        // Avoid division by zero
        if (dist > 0.0f) {
            force += normals[idx * 3] * normals[j * 3] / dist;
        }
    }

    forces[idx] = static_cast<int>(force);
}
