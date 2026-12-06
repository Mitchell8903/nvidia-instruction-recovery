// task: Calculate curl of velocity for vorticity (float3, 3D)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   v: input velocity field (float3), w: output vorticity (float3), grid_size: dimensions of the grid (int3)
// bounds: grid_size.x > 0, grid_size.y > 0, grid_size.z > 0
// launch: [grid_size.x * grid_size.y * grid_size.z], [1]
extern "C" __global__ void kernel_entry(float3* v, float3* w, int3 grid_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size.x * grid_size.y * grid_size.z) return;

    int3 coord = {idx % grid_size.x, (idx / grid_size.x) % grid_size.y, idx / (grid_size.x * grid_size.y)};
    
    // Bounds check
    if (coord.x < 1 || coord.x >= grid_size.x - 1 ||
        coord.y < 1 || coord.y >= grid_size.y - 1 ||
        coord.z < 1 || coord.z >= grid_size.z - 1) {
        return;
    }

    float3 curl = make_float3(0.0f, 0.0f, 0.0f);

    // Calculate curl using central difference
    curl.x = (v[(coord.y + 1) * grid_size.x * grid_size.z + coord.x * grid_size.z + coord.z].y -
              v[(coord.y - 1) * grid_size.x * grid_size.z + coord.x * grid_size.z + coord.z].y) /
             (2.0f * grid_size.y);
    curl.y = (v[coord.y * grid_size.x * grid_size.z + (coord.x + 1) * grid_size.z + coord.z].z -
              v[coord.y * grid_size.x * grid_size.z + (coord.x - 1) * grid_size.z + coord.z].z) /
             (2.0f * grid_size.x);
    curl.z = (v[(coord.y + 1) * grid_size.x * grid_size.z + coord.x * grid_size.z + coord.z].x -
              v[(coord.y - 1) * grid_size.x * grid_size.z + coord.x * grid_size.z + coord.z].x) /
             (2.0f * grid_size.y);

    // Swap the order of read and write to introduce WAR race
    w[idx] = curl; // Removed __syncthreads() before this line
}
