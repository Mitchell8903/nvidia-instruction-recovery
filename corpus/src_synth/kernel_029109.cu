// task: Fuse point coordinates and normals into a single `float4` representation (float3 coords, float3 normals).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* coords, float* normals, float* output, int numPoints) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numPoints) {
        float3 coord = {coords[idx * 3], coords[idx * 3 + 1], coords[idx * 3 + 2]};
        float3 normal = {normals[idx * 3], normals[idx * 3 + 1], normals[idx * 3 + 2]};
        
        if (threadIdx.x < blockDim.x / 2) {
            __syncthreads();
        }
        
        output[idx * 4] = coord.x;
        output[idx * 4 + 1] = coord.y;
        output[idx * 4 + 2] = coord.z;
        output[idx * 4 + 3] = normal.x;
    }
}
