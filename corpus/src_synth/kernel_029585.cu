// task: Store per-vertex distance to camera (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   camera_position (float3), vertices (float3*), distances (float*)
// bounds: vertices is at least size num_vertices, distances is at least size num_vertices
// launch: 1 block with blockDim.x = num_vertices

__device__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(float3 camera_position, float3* vertices, float* distances) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= blockDim.x) return;

    float3 vertex = vertices[index];
    // Removed __syncthreads() here to introduce WAR race
    distances[index] = distance(camera_position, vertex);
}
