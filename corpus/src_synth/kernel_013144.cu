// task: Marching Cubes (MC) normal calculation for isosurface (float3)
// injection_type: safe

#include <cuda_runtime.h>

// args:   grid_dim: dimensions of the volume grid (x, y, z)
// bounds: 0 <= i < x, 0 <= j < y, 0 <= k < z; all indices are in bounds
// launch: 1D launch with gridDim.x = x * y * z, blockDim.x = 1
extern "C" __global__ void kernel_entry(const float* input, const int3& grid_dim, float* output) {
    long long idx = blockIdx.x;
    if (idx >= grid_dim.x * grid_dim.y * grid_dim.z) return;

    // Extract coordinates from linear index
    int i = static_cast<int>(idx % grid_dim.x);
    int j = static_cast<int>((idx / grid_dim.x) % grid_dim.y);
    int k = static_cast<int>(idx / (grid_dim.x * grid_dim.y));

    // Calculate gradient using finite differences
    float dx = (input[(i + 1) * grid_dim.y * grid_dim.z + j * grid_dim.z + k] - input[(i - 1) * grid_dim.y * grid_dim.z + j * grid_dim.z + k]) / 2.0f;
    float dy = (input[i * grid_dim.y * grid_dim.z + (j + 1) * grid_dim.z + k] - input[i * grid_dim.y * grid_dim.z + (j - 1) * grid_dim.z + k]) / 2.0f;
    float dz = (input[i * grid_dim.y * grid_dim.z + j * grid_dim.z + (k + 1)] - input[i * grid_dim.y * grid_dim.z + j * grid_dim.z + (k - 1)]) / 2.0f;

    // Calculate normal vector
    float3 normal = make_float3(dx, dy, dz);

    // Write output
    output[idx] = normal.x;
    output[idx + grid_dim.x * grid_dim.y * grid_dim.z] = normal.y;
    output[idx + 2 * grid_dim.x * grid_dim.y * grid_dim.z] = normal.z;
}
