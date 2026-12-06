// task: K-Means: Count number of assigned points per cluster across grid using global atomics
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points: pointer to input data points, clusters: pointer to cluster centers, numPoints: number of points, numClusters: number of clusters, assignedClusters: output array for assigned cluster counts
// bounds: numPoints > 0, numClusters > 0
// launch: (numPoints + blockDim.x - 1) / blockDim.x grid size

__device__ float distance(float2 point, float2 center) {
    return hypot(point.x - center.x, point.y - center.y);
}

extern "C" __global__ void kernel_entry(float2* points, float2* clusters, int numPoints, int numClusters, int* assignedClusters) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    float minDist = 1e9;
    int assignedCluster = -1;

    for (int i = 0; i < numClusters; ++i) {
        float dist = distance(points[idx], clusters[i]);
        if (dist < minDist) {
            minDist = dist;
            assignedCluster = i;
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
    atomicAdd(&assignedClusters[assignedCluster], 1);
}
