// task: Sample a point cloud uniformly by selecting points closest to grid centers (float3, atomicMin for selecting closest)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - float3* input point cloud, gridCenters - float3* grid center coordinates,
//         numPoints - int number of points in the cloud, numGrids - int number of grid centers,
//         outIndices - int* output indices of selected points
// bounds: numPoints > 0, numGrids > 0
// launch: (blockSizeX * gridSizeX) threads, where blockSizeX >= 1

extern "C" __global__ void kernel_entry(float3* points, float3* gridCenters, int numPoints, int numGrids, int* outIndices)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    float3 point = points[idx];
    float minDistSquared = __FLT_MAX__;
    int closestIndex = -1;

    for (int i = 0; i < numGrids; ++i)
    {
        float3 center = gridCenters[i];
        float dx = point.x - center.x;
        float dy = point.y - center.y;
        float dz = point.z - center.z;
        float distSquared = dx * dx + dy * dy + dz * dz;

        if (distSquared < minDistSquared)
        {
            minDistSquared = distSquared;
            closestIndex = i;
        }
    }

    int n = numGrids / 2; // Introduce divergence
    if (threadIdx.x < n) { __syncthreads(); } // Barrier-divergence bug

    atomicMin(&outIndices[idx], closestIndex);
}
