// task: Calculate float heuristic information (eta=1/distance) for TSP
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: pointer to input data, n: number of cities, out: output array for heuristic values
// bounds: n > 0, data points are valid floats, out has enough space
// launch: gridDim.x * blockDim.x >= n

__device__ float calculate_distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* data, int n, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const int city1_idx = 2 * idx;
    const int city2_idx = 2 * ((idx + 1) % n);

    const float x1 = data[city1_idx];
    const float y1 = data[city1_idx + 1];
    const float x2 = data[city2_idx];
    const float y2 = data[city2_idx + 1];

    const float distance = calculate_distance(x1, y1, x2, y2);
    if (distance == 0.0f) {
        out[idx] = 0.0f; // Avoid division by zero
    } else {
        out[idx] = 1.0f / distance;
    }
}
