// task: Particle-in-Cell charge deposition to grid (atomic, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos - particle positions (float), weight - particle weights (float), grid - output charge grid (float), grid_size - size of the grid (int)
// bounds: 0 <= pos[i] < grid_size for all i, weight[i] >= 0.0 for all i
// launch: <<<grid_size/32 + 1, 32>>>(pos, weight, grid, grid_size)

__device__ float interpolate(float value, float low, float high) {
    return (value - low) / (high - low);
}

extern "C" __global__ void kernel_entry(const float* pos, const float* weight, float* grid, int grid_size) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= grid_size * grid_size * grid_size) return;

    long long x = tid % grid_size;
    long long y = (tid / grid_size) % grid_size;
    long long z = tid / (grid_size * grid_size);

    float wx = interpolate(pos[tid], 0.0f, grid_size - 1.0f);
    float wy = interpolate(pos[tid + grid_size * grid_size * grid_size], 0.0f, grid_size - 1.0f);
    float wz = interpolate(pos[tid + 2 * grid_size * grid_size * grid_size], 0.0f, grid_size - 1.0f);

    int ix = __float2int_rn(wx);
    int iy = __float2int_rn(wy);
    int iz = __float2int_rn(wz);

    float fx = wx - ix;
    float fy = wy - iy;
    float fz = wz - iz;

    grid[ix * grid_size * grid_size + iy * grid_size + iz] += weight[tid] * (1.0f - fx) * (1.0f - fy) * (1.0f - fz);
    if (ix + 1 < grid_size) grid[(ix + 1) * grid_size * grid_size + iy * grid_size + iz] += weight[tid] * fx * (1.0f - fy) * (1.0f - fz);
    if (iy + 1 < grid_size) grid[ix * grid_size * grid_size + (iy + 1) * grid_size + iz] += weight[tid] * (1.0f - fx) * fy * (1.0f - fz);
    if (iz + 1 < grid_size) grid[ix * grid_size * grid_size + iy * grid_size + (iz + 1)] += weight[tid] * (1.0f - fx) * (1.0f - fy) * fz;
    if (ix + 1 < grid_size && iy + 1 < grid_size) grid[(ix + 1) * grid_size * grid_size + (iy + 1) * grid_size + iz] += weight[tid] * fx * fy * (1.0f - fz);
    if (ix + 1 < grid_size && iz + 1 < grid_size) grid[(ix + 1) * grid_size * grid_size + iy * grid_size + (iz + 1)] += weight[tid] * fx * (1.0f - fy) * fz;
    if (iy + 1 < grid_size && iz + 1 < grid_size) grid[ix * grid_size * grid_size + (iy + 1) * grid_size + (iz + 1)] += weight[tid] * (1.0f - fx) * fy * fz;
    if (ix + 1 < grid_size && iy + 1 < grid_size && iz + 1 < grid_size) grid[(ix + 1) * grid_size * grid_size + (iy + 1) * grid_size + (iz + 1)] += weight[tid] * fx * fy * fz;
}
