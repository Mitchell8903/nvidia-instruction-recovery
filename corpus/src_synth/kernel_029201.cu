// task: Compute a normal map from oriented point cloud normals (float3 normals, render to texture)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   normals: input array of oriented point cloud normals (float3)
// bounds: grid size must match the number of normals
// launch: 1D grid with numNormals threads

extern "C" __global__ void kernel_entry(float3* normals, float2* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= blockDim.x * gridDim.x) return;

    // Convert normal from float3 to float2 for texture storage
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
    output[idx].x = normals[idx].x;
    output[idx].y = normals[idx].z; // z-component is stored as y in the 2D texture
}
