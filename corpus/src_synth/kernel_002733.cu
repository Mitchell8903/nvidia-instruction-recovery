// task: Compute diffuse lighting for a directional light source (float3 normal, float3 light_dir, float3 albedo).
// injection_type: safe

#include <cuda_runtime.h>

// args:   normal (float3), light_dir (float3), albedo (float3)
// bounds: none
// launch: 1D grid, block size of multiple threads per pixel

extern "C" __global__ void kernel_entry(float3* normals, float3* light_dirs, float3* albedos, float3* results, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float3 normal = normals[idx];
    float3 light_dir = light_dirs[idx];
    float3 albedo = albedos[idx];

    // Ensure bounds for dot product
    float ndotl = __fmaf_rn(normal.x, light_dir.x, __fmaf_rn(normal.y, light_dir.y, normal.z * light_dir.z));

    // Clamp to [0, 1]
    ndotl = max(0.0f, ndotl);

    // Calculate diffuse lighting
    float3 result;
    result.x = albedo.x * ndotl;
    result.y = albedo.y * ndotl;
    result.z = albedo.z * ndotl;

    results[idx] = result;
}
