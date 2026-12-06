// task: Decompress an Octree to retrieve point cloud (float3, reconstruct points from node data)
// injection_type: safe

#include <cuda_runtime.h>

// args:   node_data: float* - input octree node data
// bounds: grid.x * blockDim.x should be at least the total number of nodes in the octree
// launch: (total_nodes + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* node_data, float3* output_points)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < gridDim.x * blockDim.x)
    {
        float x = node_data[index * 4];
        float y = node_data[index * 4 + 1];
        float z = node_data[index * 4 + 2];
        float scale = node_data[index * 4 + 3];

        output_points[index] = make_float3(x, y, z);
    }
}
