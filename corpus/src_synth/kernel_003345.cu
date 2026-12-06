// task: Mipmap voxel grid for multi-resolution cone tracing (float3, 3D texture generation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   out - output array of float3, grid dimensions - int3
// bounds: grid dimensions must be power of two
// launch: 1D launch with grid size equal to the log2 of grid dimensions

__device__ float3 lerp(float3 a, float3 b, float t) {
    return make_float3(a.x + (b.x - a.x) * t,
                      a.y + (b.y - a.y) * t,
                      a.z + (b.z - a.z) * t);
}

extern "C" __global__ void kernel_entry(float* out, int3 gridDimensions) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDimensions.x * gridDimensions.y * gridDimensions.z) return;

    int x = idx % gridDimensions.x;
    int y = (idx / gridDimensions.x) % gridDimensions.y;
    int z = idx / (gridDimensions.x * gridDimensions.y);

    float3 voxel;
    // Perform mipmap interpolation logic here
    // Example:
    // voxel = interpolate_voxel(x, y, z, gridDimensions);

    out[idx + 1] = voxel.x; // Out-of-bounds write: access one past the allocated range
}
