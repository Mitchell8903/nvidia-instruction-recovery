// task: Compute N point-to-plane distances in 3D for collision checking (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points: pointer to an array of N float3s, planes: pointer to an array of N float4s, results: pointer to an array of N floats
// bounds: points and planes arrays have at least N elements
// launch: grid size is (N+255)/256, block size is 256

__device__ float point_to_plane_distance(float3 p, float4 plane) {
    return fabsf(p.x * plane.x + p.y * plane.y + p.z * plane.z + plane.w) / sqrtf(plane.x * plane.x + plane.y * plane.y + plane.z * plane.z);
}

extern "C" __global__ void kernel_entry(float3* points, float4* planes, float* results) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < gridDim.x * blockDim.x) {
        float distance = point_to_plane_distance(points[index], planes[index]);
        // Removed synchronization barrier
        results[index] = distance;  // WAR vulnerability here
    }
}
