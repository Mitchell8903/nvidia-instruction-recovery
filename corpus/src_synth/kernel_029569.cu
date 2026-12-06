// task: Compute per-vertex displacement from a texture (float3, texture lookup)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vertices - input vertices, displacements - output displacements, texture - input texture
// bounds: vertices and texture dimensions are positive integers
// launch: grid size is equal to vertex count, block size is 128

__device__ float3 lookupTexture(float u, float v, const float4* texture, int width, int height) {
    int x = __float2int_rn(u * (width - 1));
    int y = __float2int_rn(v * (height - 1));

    if (x < 0 || x >= width || y < 0 || y >= height) {
        return make_float3(0.0f, 0.0f, 0.0f);
    }

    int index = y * width + x;
    float4 texel = texture[index];

    return make_float3(texel.x, texel.y, texel.z);
}

extern "C" __global__ void kernel_entry(float3* vertices, float3* displacements, const float4* texture, int width, int height) {
    long long vertexIndex = blockIdx.x * blockDim.x + threadIdx.x;

    if (vertexIndex >= (long long)blockDim.x * gridDim.x) {
        return;
    }

    float3 vertex = vertices[vertexIndex];
    float u = vertex.x / 255.0f; // Assuming texture coordinates are in the range [0, 1]
    float v = vertex.y / 255.0f;

    float3 displacement = lookupTexture(u, v, texture, width, height);

    displacements[vertexIndex + 1] = displacement; // Out-of-bounds write
}
