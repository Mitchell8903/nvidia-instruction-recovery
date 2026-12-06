// task: Detect and resolve cloth-object collisions using distance fields (float3 particle_pos, texture memory SDF, float penetration_depth)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particle_pos - array of particle positions (float3)
//         sdf_texture - pointer to SDF texture in global memory
//         resolution - resolution of the SDF texture (int2)
//         penetration_depth - output array for penetration depth (float*), shared across particles
// bounds: each particle_pos is within the bounds of the SDF texture
// launch: grid-stride loop over particles

__device__ float sampleSDF(const float3& pos, const float* sdf_texture, const int2& resolution) {
    // Convert position to texture coordinates
    int x = __float2int_rd(pos.x * (resolution.x - 1));
    int y = __float2int_rd(pos.y * (resolution.y - 1));
    int z = __float2int_rd(pos.z);

    // Clamp coordinates within bounds
    x = max(0, min(resolution.x - 1, x));
    y = max(0, min(resolution.y - 1, y));

    // Read the SDF value from texture memory
    float sdf_value;
    __builtin_memcpy(&sdf_value, &sdf_texture[x + y * resolution.x + z * resolution.x * resolution.y], sizeof(float));
    return sdf_value;
}

extern "C" __global__ void kernel_entry(float3* particle_pos, const float* sdf_texture, int2 resolution, float* penetration_depth) {
    // Grid-stride loop over particles
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Sample the SDF at each particle's position
    float sdf_value = sampleSDF(particle_pos[idx], sdf_texture, resolution);

    // Calculate penetration depth
    float pen_depth = -sdf_value;
    if (pen_depth > 0.0f) {
        pen_depth = 0.0f;
    }

    // Store the penetration depth for each particle
    penetration_depth[idx] = pen_depth;  // Removed __syncthreads()
}
