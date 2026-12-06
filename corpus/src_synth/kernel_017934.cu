// task: Check for collision between an oriented point cloud and an octree (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points: pointer to point cloud data (float), num_points: number of points in the cloud, tree_nodes: pointer to octree nodes (int), num_nodes: number of nodes in the octree
// bounds: points and tree_nodes are valid pointers, num_points and num_nodes are positive integers
// launch: gridDim.x * blockDim.x should be at least equal to num_points

extern "C" __global__ void kernel_entry(float* points, int num_points, int* tree_nodes, int num_nodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float x = points[idx * 3];
    float y = points[idx * 3 + 1];
    float z = points[idx * 3 + 2];

    int node_idx = 0;
    while (node_idx < num_nodes) {
        int node_data = tree_nodes[node_idx];
        float node_x = __int2float_rn(node_data >> 16);
        float node_y = __int2float_rn((node_data >> 8) & 0xFF);
        float node_z = __int2float_rn(node_data & 0xFF);
        float half_size = __int2float_rn((node_data >> 24) & 0xFF) / 127.0f;

        if (x >= node_x - half_size && x <= node_x + half_size &&
            y >= node_y - half_size && y <= node_y + half_size &&
            z >= node_z - half_size && z <= node_z + half_size) {
            // Collision detected
            return;
        }

        int child_idx = (node_data >> 29) & 0x7;
        if (child_idx == 7) break; // Leaf node, no more children

        int child_offset = (node_data >> 30) & 1;
        int div = ((node_data >> 31) & 1);
        if (div) { __syncthreads(); } // Divergent barrier
        node_idx = (div) ? node_idx + 8 : child_offset;
    }

    // No collision detected
}
