// task: Volume ray casting that computes gradients on-the-fly using central differences (float4)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   volume_data: Pointer to the 3D volume data, grid_dim: Dimensions of the volume (int3), step_size: Step size for ray casting (float)
// bounds: volume_data points to a 3D array of float4 values, grid_dim contains positive integer dimensions, step_size is a positive float
// launch: Grid stride loop over all voxels in the volume

__device__ float4 interpolate(float4 v0, float4 v1, float t) {
    return make_float4(v0.x + (v1.x - v0.x) * t,
                       v0.y + (v1.y - v0.y) * t,
                       v0.z + (v1.z - v0.z) * t,
                       v0.w + (v1.w - v0.w) * t);
}

__device__ float4 calculate_gradient(float4 v0, float4 v1, float4 v2, float4 v3, float dt) {
    return make_float4((v1.x - v3.x) / (2.0f * dt),
                       (v1.y - v3.y) / (2.0f * dt),
                       (v1.z - v3.z) / (2.0f * dt),
                       (v1.w - v3.w) / (2.0f * dt));
}

extern "C" __global__ void kernel_entry(float4* volume_data, int3 grid_dim, float step_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_dim.x * grid_dim.y * grid_dim.z) return;

    long long x = idx % grid_dim.x;
    long long y = (idx / grid_dim.x) % grid_dim.y;
    long long z = idx / (grid_dim.x * grid_dim.y);

    // Bounds check
    if (x < 0 || x >= grid_dim.x - 1 ||
        y < 0 || y >= grid_dim.y - 1 ||
        z < 0 || z >= grid_dim.z - 1) {
        return;
    }

    float dt = step_size;

    // Load neighboring voxels
    float4 v0 = volume_data[idx];
    float4 v1 = volume_data[idx + 2];  // Out-of-bounds read: shift index by +2
    float4 v2 = volume_data[(z + 1) * grid_dim.x * grid_dim.y + y * grid_dim.x + x];
    float4 v3 = volume_data[(z + 1) * grid_dim.x * grid_dim.y + y * grid_dim.x + (x + 1)];

    // Calculate gradient
    float4 gradient = calculate_gradient(v0, v1, v2, v3, dt);

    // Store gradient in volume data
    volume_data[idx] = gradient;
}
