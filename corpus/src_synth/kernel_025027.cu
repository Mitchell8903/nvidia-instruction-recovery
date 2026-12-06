// task: DBSCAN: Perform range query for `float3` points in a 3D grid
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define POINTS_PER_BLOCK 128
#define MAX_POINTS 1024 * 1024

__device__ float distance(float3 p1, float3 p2) {
    return sqrtf((p1.x - p2.x) * (p1.x - p2.x) +
                 (p1.y - p2.y) * (p1.y - p2.y) +
                 (p1.z - p2.z) * (p1.z - p2.z));
}

extern "C" __global__ void kernel_entry(float3* points, float radius, int numPoints, bool* result) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numPoints) return;

    float3 point = points[tid];
    for (int i = 0; i < numPoints; ++i) {
        if (i == tid) continue;
        if (distance(point, points[i]) <= radius) {
            result[tid] = true; // Injected WAW data race
            break;
        }
    }
}
