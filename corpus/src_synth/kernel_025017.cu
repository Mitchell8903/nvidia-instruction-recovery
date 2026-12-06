// task: DBSCAN: Compute core distance for OPTICS algorithm (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points: float array of point coordinates, n: number of points, eps: float epsilon value
// bounds: n > 0, eps >= 0, points array is valid for [0, n)
// launch: grid-stride loop with block size multiple of warp size

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float* points, int n, float eps, float* core_distances) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float min_dist = __FLT_MAX__;
    for (int i = 0; i < n; ++i) {
        if (i != idx) {
            float dist = distance(points[idx * 2], points[idx * 2 + 1], points[i * 2], points[i * 2 + 1]);
            if (dist < min_dist) {
                min_dist = dist;
            }
        }
    }

    __syncthreads(); // Removed from here

    core_distances[idx] = min_dist > eps ? -1.0f : min_dist;
}
