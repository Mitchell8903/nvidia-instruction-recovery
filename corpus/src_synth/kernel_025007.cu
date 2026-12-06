// task: DBSCAN: Resolve conflicting cluster assignments using `atomicMin` on label array
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points: input point coordinates (float3*), labels: output cluster labels (int*), numPoints: number of points (int)
// bounds: numPoints > 0, points and labels are valid pointers in device memory
// launch: grid-stride loop over points, block size should be a power of two for efficient __syncthreads()

extern "C" __global__ void kernel_entry(float3* points, int* labels, int numPoints) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    float minDist = 1e9f;
    int minLabel = -1;
    for (int i = 0; i < numPoints; ++i) {
        if (i == idx) continue;
        float dx = points[idx].x - points[i].x;
        float dy = points[idx].y - points[i].y;
        float dz = points[idx].z - points[i].z;
        float dist = dx * dx + dy * dy + dz * dz;
        if (dist < minDist) {
            minDist = dist;
            minLabel = labels[i];
        }
    }

    atomicMin(&labels[idx], minLabel); // Remove __syncthreads() here
}
