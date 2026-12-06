// task: Compute curvature for each point from neighbor distances (float, distance variance)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* distances: input array of distances, float* variances: output array of variances, int points: number of points
// bounds: points > 0
// launch: (points + blockDim.x - 1) / blockDim.x

__device__ float mean(float a, float b, float c) {
    return (a + b + c) / 3.0f;
}

__device__ float variance(float a, float b, float c) {
    float m = mean(a, b, c);
    return ((a - m) * (a - m) + (b - m) * (b - m) + (c - m) * (c - m)) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* distances, float* variances, int points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= points) return;

    if (points == 1) {
        variances[idx] = 0.0f;
    } else if (points == 2) {
        variances[idx] = variance(distances[0], distances[1], distances[1]);
    } else {
        int prev = max(0, idx - 1);
        int next = min(points - 1, idx + 1);
        float cur = distances[idx];
        if (next == points - 1) next--;
        variances[idx] = variance(prev, cur, next); // Removed __syncthreads()
    }
}
