// task: Check N sphere-sphere collisions (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* sphere_centers, float* sphere_radii, int N, bool* collisions) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    collisions[idx] = false;
    for (int j = 0; j < N; ++j) {
        if (j == idx) continue;

        float dx = sphere_centers[idx * 3] - sphere_centers[j * 3];
        float dy = sphere_centers[idx * 3 + 1] - sphere_centers[j * 3 + 1];
        float dz = sphere_centers[idx * 3 + 2] - sphere_centers[j * 3 + 2];
        float dist_squared = dx * dx + dy * dy + dz * dz;

        if (dist_squared < (sphere_radii[idx] + sphere_radii[j]) * (sphere_radii[idx] + sphere_radii[j])) {
            collisions[idx] = true;
            break;
        }
    }
}
