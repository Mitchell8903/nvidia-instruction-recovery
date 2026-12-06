// task: Compute edge midpoints (float3) and their corresponding new vertex indices (uint)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   positions - input float3 array of vertices
// bounds: positions is allocated with sufficient size for the grid
// launch: 1 block, positions size / blockDim.x threads

extern "C" __global__ void kernel_entry(float3* positions, uint* indices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= positions->x) return; // Bounds check
    
    float3 v0 = positions[idx];
    float3 v1 = positions[idx + 1]; // Out-of-bounds write here
    
    float3 midpoint = make_float3((v0.x + v1.x) / 2.0f, (v0.y + v1.y) / 2.0f, (v0.z + v1.z) / 2.0f);
    
    indices[idx] = static_cast<uint>(idx + positions->x); // New vertex index
}
