// task: Calculate half precision attractiveness for 2D fireflies
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x1, y1, x2, y2 - coordinates of two fireflies
// bounds: x, y in [0, 1]
// launch: 1D grid with num_fireflies threads

__device__ float half_precision_attractiveness(float x1, float y1, float x2, float y2) {
    const float MAX_DISTANCE = 1.0f;
    float distance = sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
    if (distance > MAX_DISTANCE) return 0.0f;
    return 1.0f - (distance / MAX_DISTANCE);
}

extern "C" __global__ void kernel_entry(float* output, float* x_coords, float* y_coords, int num_fireflies) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_fireflies) return;

    float attractiveness = 0.0f;
    for (int i = 0; i < num_fireflies; ++i) {
        if (i == idx) continue;
        attractiveness += half_precision_attractiveness(x_coords[idx], y_coords[idx], x_coords[i], y_coords[i]);
    }
    output[idx] = attractiveness / (num_fireflies - 1); // Removed __syncthreads() here
}
