// task: Point cloud removal of duplicate points (float, hash-based, atomic)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points: input point cloud, float4[3] * numPoints
// bounds: numPoints > 0, points is allocated and valid for at least numPoints elements
// launch: grid-stride loop with any positive grid/block size

extern "C" __global__ void kernel_entry(float4* points, int numPoints) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numPoints)) return;

    float4 currentPoint = points[idx];
    bool isUnique = true;

    for (long long i = 0; i < idx; ++i) {
        if (points[i].x == currentPoint.x && 
            points[i].y == currentPoint.y && 
            points[i].z == currentPoint.z) {
            isUnique = false;
            break;
        }
    }

    // Remove the sync thread to introduce WAR race
    __syncthreads();

    if (!isUnique) {
        points[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
