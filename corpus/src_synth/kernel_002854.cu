// task: Pack ray data (origin, direction, t_min, t_max) into 128-bit structure (float4, float2, uint2).
// injection_type: safe

#include <cuda_runtime.h>

__device__ __forceinline__ void packRay(float3 origin, float3 direction, float t_min, float t_max, float4& rayOrigin, float2& rayDirection, uint2& rayTBounds) {
    rayOrigin.x = origin.x;
    rayOrigin.y = origin.y;
    rayOrigin.z = origin.z;

    rayDirection.x = direction.x;
    rayDirection.y = direction.y;

    rayTBounds.x = __float_as_uint(t_min);
    rayTBounds.y = __float_as_uint(t_max);
}

extern "C" __global__ void kernel_entry(float3* origins, float3* directions, float* t_mins, float* t_maxs, float4* packedOrigins, float2* packedDirections, uint2* packedTBounds) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    packRay(origins[idx], directions[idx], t_mins[idx], t_maxs[idx], packedOrigins[idx], packedDirections[idx], packedTBounds[idx]);
}
