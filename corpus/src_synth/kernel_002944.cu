// task: Generate shadow rays towards point lights (float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* rays, int ray_count,
    float* lights, int light_count,
    float* results) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ray_count) return;

    float best_distance = 1e30f;
    for (int l = 0; l < light_count; ++l) {
        float dx = lights[l * 4] - rays[idx * 3];
        float dy = lights[l * 4 + 1] - rays[idx * 3 + 1];
        float dz = lights[l * 4 + 2] - rays[idx * 3 + 2];
        float distance_squared = dx * dx + dy * dy + dz * dz;
        if (distance_squared < best_distance) {
            best_distance = distance_squared;
        }
    }

    results[idx] = sqrtf(best_distance);
}
