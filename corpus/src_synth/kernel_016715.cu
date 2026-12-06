// task: Perform `int` collision detection for `struct Particle` using a `global grid-based acceleration structure`.
// injection_type: raw_data_race

#include <cuda_runtime.h>

struct Particle {
    float x, y;
};

__device__ bool check_collision(Particle p1, Particle p2) {
    float dx = p1.x - p2.x;
    float dy = p1.y - p2.y;
    return dx * dx + dy * dy <= 0.25f; // simple radius-based collision detection
}

extern "C" __global__ void kernel_entry(Particle* p, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    for (int j = 0; j < n; ++j) {
        if (j != idx && check_collision(p[idx], p[j])) {
            // Handle collision
            __threadfence(); // Remove this to introduce the race
            p[idx].x += 1.0f;
            p[idx].y += 1.0f;
        }
    }
}
