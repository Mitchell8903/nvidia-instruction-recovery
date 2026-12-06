// task: Compute distance of each float3 vertex from a given float3 point
// injection_type: safe

// args:   vertices - input array of vertices, point - fixed point to compute distance from
// bounds: vertices is a pointer to float3 values, point is a single float3 value
// launch: grid-stride loop, each thread computes the distance for one vertex

#include <cuda_runtime.h>

__device__ float distance(float3 v1, float3 v2) {
    return sqrtf((v1.x - v2.x) * (v1.x - v2.x) + 
                 (v1.y - v2.y) * (v1.y - v2.y) + 
                 (v1.z - v2.z) * (v1.z - v2.z));
}

extern "C" __global__ void kernel_entry(float3* vertices, float3 point, float* distances, int numVertices) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < numVertices) {
        distances[index] = distance(vertices[index], point);
    }
}
