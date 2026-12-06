// task: Range query for 2D points (float, within radius, brute force)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - input 2D point array, radius - search radius, result - output index array
// bounds: points size is N, result size is M
// launch: at least one block to handle all points

__device__ float distance(float2 p1, float2 p2) {
    return sqrtf((p1.x - p2.x) * (p1.x - p2.x) + (p1.y - p2.y) * (p1.y - p2.y));
}

extern "C" __global__ void kernel_entry(float* points, float radius, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long N = gridDim.x * blockDim.x;

    if (idx >= N) return;

    float2 p1 = make_float2(points[idx * 4], points[idx * 4 + 1]);
    int match_count = 0;

    for (long long i = 0; i < N; ++i) {
        if (i == idx) continue;
        float2 p2 = make_float2(points[i * 4], points[i * 4 + 1]);
        if (distance(p1, p2) <= radius) {
            result[idx * 2] = static_cast<int>(match_count);
            result[idx * 2 + 1] = static_cast<int>(i);
            match_count++;
        }
    }

    // Removed __syncthreads() to introduce raw data race
}
