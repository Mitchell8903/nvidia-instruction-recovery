// task: Update float firefly position towards brighter fireflies
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define MAX_FIREFLIES 1024

__device__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(float3 positions[MAX_FIREFLIES], float3 velocities[MAX_FIREFLIES], float brightness[MAX_FIREFLIES], float global_brightness, float step_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= MAX_FIREFLIES) return;

    float3 position = positions[idx];
    float3 velocity = velocities[idx];
    float local_brightness = brightness[idx];

    float max_brightness = -1.0f;
    float3 best_position = make_float3(0.0f, 0.0f, 0.0f);

    for (int i = 0; i < MAX_FIREFLIES; ++i) {
        if (i == idx) continue;

        float d = distance(position, positions[i]);
        if (d > 0.0f && local_brightness < brightness[i]) {
            float influence = brightness[i] / (1.0f + d);
            best_position.x += positions[i].x * influence;
            best_position.y += positions[i].y * influence;
            best_position.z += positions[i].z * influence;

            if (influence > max_brightness) {
                max_brightness = influence;
            }
        }
    }

    // Remove __syncthreads() here
    // __syncthreads();

    if (max_brightness > 0.0f) {
        velocity.x = step_size * (best_position.x - position.x) / max_brightness;
        velocity.y = step_size * (best_position.y - position.y) / max_brightness;
        velocity.z = step_size * (best_position.z - position.z) / max_brightness;

        position.x += velocity.x;
        position.y += velocity.y;
        position.z += velocity.z;

        positions[idx] = position;
        velocities[idx] = velocity;
    }
}
