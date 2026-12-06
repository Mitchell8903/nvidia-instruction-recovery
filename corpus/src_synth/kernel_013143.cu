// task: Marching Cubes (MC) vertex generation for isosurface (float3)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   f: input scalar field, grid_dim: dimensions of the grid, iso_value: isovalue to contour
// bounds: grid_dim.x, grid_dim.y, grid_dim.z > 0
// launch: (grid_dim.x + blockDim.x - 1) / blockDim.x * ((grid_dim.y + blockDim.y - 1) / blockDim.y) * ((grid_dim.z + blockDim.z - 1) / blockDim.z)

__device__ float3 interpolate(float v0, float v1, float iso_value) {
    return make_float3((iso_value - v0) / (v1 - v0), v0, v1);
}

extern "C" __global__ void kernel_entry(const float* f, const dim3 grid_dim, float iso_value, float3* vertices) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= grid_dim.x || y >= grid_dim.y || z >= grid_dim.z) return;

    long long idx0 = x + y * grid_dim.x + z * grid_dim.x * grid_dim.y;
    long long idx1 = (x + 1 < grid_dim.x) ? idx0 + 1 : idx0;
    long long idx2 = (y + 1 < grid_dim.y) ? idx0 + grid_dim.x : idx0;
    long long idx3 = (z + 1 < grid_dim.z) ? idx0 + grid_dim.x * grid_dim.y : idx0;

    float v0 = f[idx0];
    float v1 = f[idx1];

    if ((v0 >= iso_value && v1 < iso_value) ||
        (v0 < iso_value && v1 >= iso_value)) {
        vertices[grid_dim.x * grid_dim.y * z + grid_dim.x * y + x] = interpolate(v0, v1, iso_value);
    }

    float v2 = f[idx2];
    float v3 = f[idx3];
}
