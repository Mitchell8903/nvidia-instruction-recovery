// task: Query Octree for radius search (float3 query, single thread per query)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   query - float3, position of the query point
// bounds: queries are within a fixed bounding box defined by [min_bound, max_bound]
// launch: one thread per query

extern "C" __global__ void kernel_entry(float3* min_bound, float3* max_bound, int* tree_nodes, float radius, float3 query) {
    // Calculate global index
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return;

    // Check if query is within bounding box
    if (query.x < min_bound[idx].x || query.x > max_bound[idx].x ||
        query.y < min_bound[idx].y || query.y > max_bound[idx].y ||
        query.z < min_bound[idx].z || query.z > max_bound[idx].z) {
        return;
    }

    // Perform radius search within the node
    const int node_index = tree_nodes[idx];
    if (node_index >= 0 && node_index < gridDim.x * blockDim.x) {
        // Introduce out-of-bounds write by shifting index +1
        min_bound[node_index + 1] = query;  // Vulnerable line
    }
}
