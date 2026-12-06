// task: Apply a per-vertex color gradient (float4) based on position
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vertices (float4), positions (float3), colors (float4), numVertices (int)
// bounds: vertices, positions, colors are not null; 0 <= i < numVertices
// launch: gridDim.x * blockDim.x >= numVertices

__device__ float4 computeGradient(float3 pos) {
    // Example gradient computation: use position x as a scalar for color intensity
    float4 gradient = make_float4(pos.x, pos.x, pos.x, 1.0f);
    return gradient;
}

extern "C" __global__ void kernel_entry(float4* vertices, float3* positions, float4* colors, int numVertices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numVertices) {
        float4 vertex = vertices[idx];
        float3 pos = positions[idx];
        float4 gradient = computeGradient(pos);

        // Apply gradient to color
        colors[idx] = make_float4(
            vertex.x * gradient.x,
            vertex.y * gradient.y,
            vertex.z * gradient.z,
            vertex.w * gradient.w
        );

        // Introduce oob_read vulnerability
        float3 outOfBounds = positions[idx + 1];  // Shift index by +1
    }
}
