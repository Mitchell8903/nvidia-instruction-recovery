// task: Perform a GPU-accelerated Octree-based point cloud compression (float3, store node data as `uint` bitmasks)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - input float3 point cloud, n_points - number of points, nodes - output uint node buffer, max_depth - maximum depth of octree
// bounds: points is a valid pointer, n_points > 0, max_depth > 0, nodes has enough space to store the nodes
// launch: grid-stride loop, each thread processes one point

extern "C" __global__ void kernel_entry(float3* points, int n_points, uint* nodes, int max_depth) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    // Convert float3 to int3 for octree indexing
    int3 point_int;
    point_int.x = __float2int_rn(points[idx].x);
    point_int.y = __float2int_rn(points[idx].y);
    point_int.z = __float2int_rn(points[idx].z);

    // Initialize node index and depth
    int node_idx = 0;
    int current_depth = 0;

    // Traverse the octree to find the leaf node for this point
    while (current_depth < max_depth) {
        int child_index = ((point_int.x & 1) << 2) | ((point_int.y & 1) << 1) | (point_int.z & 1);
        if (!(nodes[node_idx] & (1ULL << child_index))) {
            nodes[node_idx] |= (1ULL << child_index);
            node_idx = (node_idx * 8) + child_index;
        } else {
            node_idx = (nodes[node_idx] >> (child_index * 6)) & ((1ULL << 6) - 1);
        }
        point_int.x >>= 1;
        point_int.y >>= 1;
        point_int.z >>= 1;
        current_depth++;
    }

    // Store the point data in the leaf node
    __threadfence(); // Removed to introduce RAW race
    nodes[node_idx] |= (1ULL << 6); // Mark as occupied
}
