// task: Compute per-vertex texture coordinate atlas packing (float2)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vertices: input vertex positions (float3), nVertices: number of vertices, maxTexels: maximum texels per row/column, outCoords: output texture coordinates (float2)
// bounds: nVertices > 0, maxTexels > 0, vertices[i].x and vertices[i].y are within the range [0, 1]
// launch: grid-stride loop with one block per vertex
extern "C" __global__ void kernel_entry(float3* vertices, int nVertices, int maxTexels, float2* outCoords) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nVertices) return;

    float3 v = vertices[i];
    int texelX = __float2int_rn(v.x * maxTexels);
    int texelY = __float2int_rn(v.y * maxTexels);

    outCoords[i].x = static_cast<float>(texelX + 1) / maxTexels; // Out-of-bounds write
    outCoords[i].y = static_cast<float>(texelY) / maxTexels;
}
