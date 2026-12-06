// task: Generate G-buffer (depth, normal, albedo, material ID) from scene geometry (float4)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4* positions, float4* normals, float4* albedos, int4* materialIDs, float* depths, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idx = static_cast<long long>(y) * width + x;

    if (x >= width || y >= height) return;

    depths[idx] = positions[idx].w; // WAW race: multiple threads can write to depths[idx]
    normals[idx] = normals[idx];
    albedos[idx] = albedos[idx];
    materialIDs[idx] = make_int4(static_cast<int>(positions[idx].w), 0, 0, 0);
}
