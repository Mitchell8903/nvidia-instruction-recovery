// task: Compute signed distance field from point cloud (float3, grid, KNN approach)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, float* grid, int* indices, int* counts, int N, int W, int H) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    const int idx = y * W + x;
    float min_dist = __FLT_MAX__;

    for (int i = 0; i < counts[idx] + 1; ++i) { // Out-of-bounds READ introduced here
        const int point_idx = indices[idx * N + i];
        const float3 point = {points[point_idx * 3], points[point_idx * 3 + 1], points[point_idx * 3 + 2]};
        const float dist = (point.x - x) * (point.x - x) + (point.y - y) * (point.y - y) + (point.z - 0) * (point.z - 0);
        if (dist < min_dist) {
            min_dist = dist;
        }
    }

    grid[idx] = min_dist;
}
