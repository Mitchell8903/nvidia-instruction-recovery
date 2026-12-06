// task: Compute point-to-plane distances for ICP (float3, using point normals)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float distance(float3 p, float4 plane) {
    return fabsf(p.x * plane.x + p.y * plane.y + p.z * plane.z - plane.w) / sqrtf(plane.x * plane.x + plane.y * plane.y + plane.z * plane.z);
}

extern "C" __global__ void kernel_entry(float3* points, float4* planes, float* distances, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_points) {
        distances[idx] = distance(points[idx], planes[idx]);
    }
    // Introduce OOB write
    distances[idx] = distance(points[idx], planes[idx]);  // Removed bounds guard
}
