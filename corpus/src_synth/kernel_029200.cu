// task: Filter point cloud based on projected 2D convex hull (float3, check if point projects inside 2D hull)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - float3* of size N, representing 3D points
// bounds: points array must be valid for all indices from 0 to N-1
// launch: 2D block and grid launch with blockDim.x = blockDim.y = 8, gridDim.x * blockDim.x >= ceil(N/64)

extern "C" __global__ void kernel_entry(float3* points, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float2 projectedPoint = make_float2(points[idx].x, points[idx].y);
    bool insideHull = false;

    // Placeholder for actual convex hull check logic
    // This is a dummy implementation that assumes the convex hull is defined by vertices [0, 1]
    if ((projectedPoint.x >= 0 && projectedPoint.x <= 1) &&
        (projectedPoint.y >= 0 && projectedPoint.y <= 1)) {
        insideHull = true;
    }

    // Introduce WAW data race
    points[idx].z = insideHull ? 1.0f : 0.0f; // Removed atomic operation and if guard
}
