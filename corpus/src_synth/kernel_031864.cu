// task: Apply collision avoidance logic for adjacent vehicles (float)
// injection_type: oob_read

#include <cuda_runtime.h>

#define VEHICLE_COUNT 1024

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(
    const float* vehicle_positions_x,
    const float* vehicle_positions_y,
    const float* vehicle_speeds,
    float* avoidance_forces_x,
    float* avoidance_forces_y,
    float max_distance
) {
    long long int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= VEHICLE_COUNT) return;

    float x1 = vehicle_positions_x[idx];
    float y1 = vehicle_positions_y[idx];
    float speed = vehicle_speeds[idx];

    avoidance_forces_x[idx] = 0.0f;
    avoidance_forces_y[idx] = 0.0f;

    __syncthreads();

    for (long long int j = 0; j < VEHICLE_COUNT + 1; ++j) { // Loop upper-bound is one past the end
        if (idx == j) continue;

        float x2 = vehicle_positions_x[j]; // Out-of-bounds read here
        float y2 = vehicle_positions_y[j];

        float dist = distance(x1, y1, x2, y2);
        if (dist < max_distance && dist > 0.0f) {
            float dx = x2 - x1;
            float dy = y2 - y1;

            avoidance_forces_x[idx] -= dx / dist * speed;
            avoidance_forces_y[idx] -= dy / dist * speed;
        }
    }

    __syncthreads();
}
