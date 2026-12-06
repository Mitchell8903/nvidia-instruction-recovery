// task: Store lightmap coefficients for real-time GI (float3, per-vertex or per-texel)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float3 calculateCoefficient(float3 vertex, int lightmapIndex) {
    // Placeholder for actual coefficient calculation logic
    return make_float3(0.5f, 0.5f, 0.5f);
}

extern "C" __global__ void kernel_entry(float3* outCoefficients, const float3* vertices, int numVertices, int numLightmaps) {
    int vertexIdx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (vertexIdx < numVertices) {
        for (int lightmapIdx = 0; lightmapIdx <= numLightmaps; ++lightmapIdx) { // Out-of-bounds read here
            outCoefficients[vertexIdx * numLightmaps + lightmapIdx] = calculateCoefficient(vertices[vertexIdx], lightmapIdx);
        }
    }
}
