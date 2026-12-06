// task: Compute normal vectors for a 2D line segment (float2 points, vector perpendicular)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float2 computeNormal(float2 p0, float2 p1) {
    float dx = p1.x - p0.x;
    float dy = p1.y - p0.y;
    return make_float2(-dy, dx);
}

extern "C" __global__ void kernel_entry(const float2 *points, float2 *normals, int numSegments) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numSegments) {
        normals[idx] = computeNormal(points[idx * 2], points[idx * 2 + 1]); // OOB write here
    }
}
