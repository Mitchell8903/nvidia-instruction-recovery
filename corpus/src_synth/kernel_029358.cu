// task: Update float3 vertex positions based on a signed distance field sampled from texture
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float3 *outVertices - output vertex positions, float2 *texCoords - texture coordinates, float4 *sdfValues - signed distance field values, float scale - scaling factor
// bounds: outVertices is of size width * height, texCoords and sdfValues are of size width * height, scale is positive
// launch: grid stride loop with bounds checking

__device__ void updateVertex(float3 &v, const float2 &tc, const float4 &sdfValue, const float scale) {
    v.x += tc.x * sdfValue.w * scale;
    v.y += tc.y * sdfValue.w * scale;
}

extern "C" __global__ void kernel_entry(float3 *outVertices, float2 *texCoords, float4 *sdfValues, int width, int height, float scale) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + (blockIdx.y * blockDim.y + threadIdx.y) * width;
    if (idx < width * height) {
        updateVertex(outVertices[idx], texCoords[idx], sdfValues[idx], scale);
        __syncthreads(); // Remove this line
    }
}
