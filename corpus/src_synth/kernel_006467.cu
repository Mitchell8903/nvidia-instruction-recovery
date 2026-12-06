// task: Interpolate grid forces to particles (float3, linear interpolation, PPPM).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   forces - float3 pointer to particle forces
//         particles - float4 pointer to particles' positions and weights
//         grid - float4 pointer to grid points
// bounds: grid dimensions are multiples of blockDim.x, blockDim.y, blockDim.z
// launch: gridDim.x * blockDim.x == grid width
//         gridDim.y * blockDim.y == grid height
//         gridDim.z * blockDim.z == grid depth

extern "C" __global__ void kernel_entry(float4* forces, float4* particles, const float4* grid, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float3 pos = make_float3(particles[idx].x, particles[idx].y, particles[idx].z);
    float weight = particles[idx].w;

    int ix1 = __float2int_rn(pos.x);
    int iy1 = __float2int_rn(pos.y);
    int iz1 = __float2int_rn(pos.z);

    ix1 = max(0, min(ix1, gridDim.x - 2));
    iy1 = max(0, min(iy1, gridDim.y - 2));
    iz1 = max(0, min(iz1, gridDim.z - 2));

    int ix2 = ix1 + 1;
    int iy2 = iy1 + 1;
    int iz2 = iz1 + 1;

    float fx = pos.x - ix1;
    float fy = pos.y - iy1;
    float fz = pos.z - iz1;

    float4 f111, f112, f121, f122, f211, f212, f221, f222;
    f111 = grid[ix1 * blockDim.y * blockDim.z + iy1 * blockDim.z + iz1];
    f112 = grid[ix1 * blockDim.y * blockDim.z + iy1 * blockDim.z + iz2];
    f121 = grid[ix1 * blockDim.y * blockDim.z + iy2 * blockDim.z + iz1];
    f122 = grid[ix1 * blockDim.y * blockDim.z + iy2 * blockDim.z + iz2];
    f211 = grid[ix2 * blockDim.y * blockDim.z + iy1 * blockDim.z + iz1];
    f212 = grid[ix2 * blockDim.y * blockDim.z + iy1 * blockDim.z + iz2];
    f221 = grid[ix2 * blockDim.y * blockDim.z + iy2 * blockDim.z + iz1];
    f222 = grid[ix2 * blockDim.y * blockDim.z + iy2 * blockDim.z + iz2];

    // Removed __syncthreads() to introduce WAR data race
    float3 force;
    force.x = fx * (fy * (f122.w - f112.w) - fy * (f221.w - f211.w)) +
               (1.0f - fx) * (fy * (f121.w - f111.w) - fy * (f222.w - f212.w));
    force.y = fx * (fz * (f222.w - f122.w) - fz * (f212.w - f112.w)) +
               (1.0f - fx) * (fz * (f221.w - f121.w) - fz * (f211.w - f111.w));
    force.z = fy * (fz * (f222.w - f212.w) - fz * (f122.w - f112.w)) +
               (1.0f - fy) * (fz * (f221.w - f211.w) - fz * (f121.w - f111.w));

    forces[idx] = make_float4(force.x, force.y, force.z, 0.0f);
}
