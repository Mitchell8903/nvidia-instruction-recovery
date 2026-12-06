// task: Compute 3D voxel grid representation (int8, occupancy grid from points)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points: input point cloud data as float4, N: number of points, bounds: grid bounds as int4 (x_min, y_min, z_min, size), output: voxel grid as int8
// bounds: points are within the grid bounds
// launch: gridDim.x * blockDim.x should be at least N
extern "C" __global__ void kernel_entry(const float4* points, const int N, const int4 bounds, int8_t* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const float4 p = points[idx];
    const int x = static_cast<int>(p.x - bounds.x);
    const int y = static_cast<int>(p.y - bounds.y);
    const int z = static_cast<int>(p.z - bounds.z);

    if (x >= 0 && x < bounds.w && y >= 0 && y < bounds.w && z >= 0 && z < bounds.w) {
        const int offset = z * bounds.w * bounds.w + y * bounds.w + x;
        output[offset] += 1; // Removed atomicAdd and moved write before synchronization
    }
}
