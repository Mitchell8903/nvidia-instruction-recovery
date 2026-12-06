// task: Determine shortest path between two points on a 3D mesh surface (geodesic distance, float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: Starting point coordinates (float), dst: Destination point coordinates (float)
// bounds: Points are within the bounds of the mesh.
// launch: Launch with grid-stride loop, assuming points are valid and within mesh bounds.

__device__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(float srcX, float srcY, float srcZ, float dstX, float dstY, float dstZ, float* result) {
    const float3 src = {srcX, srcY, srcZ};
    const float3 dst = {dstX, dstY, dstZ};
    
    *result = distance(src, dst); // Injected WAW data race here
}
