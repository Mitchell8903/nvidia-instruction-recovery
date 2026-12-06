// task: Intersect ray with infinite plane (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float dotProduct(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ float distanceToPlane(float3 rayOrigin, float3 rayDirection, float3 planeNormal, float planeOffset) {
    return dotProduct(rayDirection, planeNormal) > 0.0f
        ? (planeOffset - dotProduct(rayOrigin, planeNormal)) / dotProduct(rayDirection, planeNormal)
        : -(planeOffset + dotProduct(rayOrigin, planeNormal)) / dotProduct(rayDirection, planeNormal);
}

extern "C" __global__ void kernel_entry(float3 *rayOrigins, float3 *rayDirections, float3 *planeNormals, float *planeOffsets,
                                          float *distances, int numRays) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numRays) {
        distances[idx] = distanceToPlane(rayOrigins[idx], rayDirections[idx], planeNormals[idx], planeOffsets[idx]);
    }
}
