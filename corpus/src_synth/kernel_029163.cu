// task: Sample points uniformly from existing point cloud using grid approach (float3, choose one point per grid cell)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points: pointer to input float3 array of N points
//         output: pointer to output float3 array of M points
//         grid_size: int, size of the grid in each dimension
// bounds: N > 0, grid_size > 0
// launch: gridDim.x = (N + grid_size - 1) / grid_size, blockDim.x = grid_size
extern "C" __global__ void kernel_entry(const float3* points, float3* output, int grid_size)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= points->x * points->y * points->z) return;

    const int x = idx % grid_size;
    const int y = (idx / grid_size) % grid_size;
    const int z = (idx / (grid_size * grid_size)) % grid_size;

    const float3 cell_min = make_float3(x, y, z);
    const float3 cell_max = make_float3(x + 1.0f, y + 1.0f, z + 1.0f);

    int count = 0;
    for (int i = 0; i < points->x * points->y * points->z && count < grid_size * grid_size * grid_size; ++i)
    {
        const float3 p = points[i];
        if (p.x >= cell_min.x && p.x < cell_max.x &&
            p.y >= cell_min.y && p.y < cell_max.y &&
            p.z >= cell_min.z && p.z < cell_max.z)
        {
            output[count++] = p;
        }
    }

    if (threadIdx.x < 16) __syncthreads();
}
