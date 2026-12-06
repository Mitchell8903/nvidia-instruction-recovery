// task: Evaluate float fitness for moth and flame positions
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float distanceSquared(float x1, float y1, float x2, float y2) {
    return (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1);
}

extern "C" __global__ void kernel_entry(float* moth_positions, float* flame_positions, float* fitness_scores, int num_moths) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_moths) return;

    float x_moth = moth_positions[idx * 2];
    float y_moth = moth_positions[idx * 2 + 1];
    float min_distance_squared = __FLT_MAX__;

    for (int i = 0; i <= num_moths; ++i) { // Injection: Change '<' to '<='
        if (i == idx) continue;
        float x_flame = flame_positions[i * 2]; // Injection: No change needed here
        float y_flame = flame_positions[i * 2 + 1];
        float distance_squared = distanceSquared(x_moth, y_moth, x_flame, y_flame);
        min_distance_squared = fminf(min_distance_squared, distance_squared);
    }

    fitness_scores[idx] = 1.0f / (min_distance_squared + 1.0f);
}
