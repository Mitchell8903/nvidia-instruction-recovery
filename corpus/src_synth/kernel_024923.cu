// task: K-Means: Assign float points to nearest centroid using warp-level min reduction
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input data points
// bounds: gridDim.x * blockDim.x points, each thread processes one point
// launch: 1D grid, 1D block with warp size threads

__device__ float distance2(float4 p1, float4 p2) {
    float dx = p1.x - p2.x;
    float dy = p1.y - p2.y;
    float dz = p1.z - p2.z;
    float dw = p1.w - p2.w;
    return dx * dx + dy * dy + dz * dz + dw * dw;
}

extern "C" __global__ void kernel_entry(float4* x, float4* centroids, int* labels, int k) {
    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= gridDim.x * blockDim.x) return;

    float4 point = x[gid];
    float minDist2 = 1e38f; // large initial value
    int closestCentroid = -1;

    for (int i = 0; i < k; ++i) {
        float dist2 = distance2(point, centroids[i]);
        if (dist2 < minDist2) {
            minDist2 = dist2;
            closestCentroid = i;
        }
    }

    labels[gid] = closestCentroid; // WAW data race here
}
