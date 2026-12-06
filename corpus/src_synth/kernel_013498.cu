// task: Calculate signed distance to an implicit surface (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* distances, const float* positions, const float* centers, int num_points, int num_centers) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float px = positions[idx * 3];
    float py = positions[idx * 3 + 1];
    float pz = positions[idx * 3 + 2];

    float min_dist = __FLT_MAX__;
    for (int i = 0; i < num_centers; ++i) {
        float cx = centers[i * 3];
        float cy = centers[i * 3 + 1];
        float cz = centers[i * 3 + 2];

        float dx = px - cx;
        float dy = py - cy;
        float dz = pz - cz;

        float dist = sqrtf(dx * dx + dy * dy + dz * dz);
        if (dist < min_dist) {
            min_dist = dist;
        }
    }

    distances[idx] = min_dist;
}
