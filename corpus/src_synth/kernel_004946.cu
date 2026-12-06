// task: Nearest neighbor search for `float2` points in a grid (brute force per cell)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   xq: query point [0], points: dataset [1], n: number of points [2], r: radius [3]
// bounds: n > 0, r > 0
// launch: grid-stride loop over n

__device__ float distance(float2 a, float2 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
}

extern "C" __global__ void kernel_entry(const float2 xq, const float2* points, int n, float r) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float min_dist = 0.0f;
    for (int i = 0; i < n; ++i) {
        float d = distance(xq, points[i]);
        // Removed __syncthreads() barrier
        if (d < r && (min_dist == 0.0f || d < min_dist)) {
            min_dist = d;
        }
    }

    // Store result or perform other operations
}
