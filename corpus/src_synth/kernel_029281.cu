// task: Filter points based on minimum distance to a specified seed point (float3, discard points too close)
// injection_type: safe

#include <cuda_runtime.h>

// args:   seedPoint (the seed point to filter against), minDist (minimum distance to keep a point)
// bounds: points must be of type float3 and have at least one element
// launch: grid stride loop, block size should be multiples of 4

extern "C" __global__ void kernel_entry(float3* points, int numPoints, float3 seedPoint, float minDist) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numPoints) return;

    float3 point = points[idx];
    float dx = point.x - seedPoint.x;
    float dy = point.y - seedPoint.y;
    float dz = point.z - seedPoint.z;
    float distSquared = dx * dx + dy * dy + dz * dz;

    if (distSquared < minDist * minDist) {
        points[idx] = make_float3(0.0f, 0.0f, 0.0f);
    }
}
