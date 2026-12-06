// task: Query Octree for k-nearest neighbors (float3 query, single thread per query)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   query - float3 query point
// bounds: query is valid within octree bounds
// launch: one thread per query

__device__ float distance2(float3 a, float3 b) {
    return (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z);
}

extern "C" __global__ void kernel_entry(float3 query, float* out_distances, int* out_indices, int num_nodes, const float* node_bounds, const int* node_children, const float3* node_centers, const int* node_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    float min_dist2 = __FLT_MAX__;
    int nearest_index = -1;

    for (int i = 0; i < 8; ++i) {
        int child_idx = node_children[idx * 8 + i];
        if (child_idx == -1) continue;

        float3 child_center = node_centers[child_idx];
        float dist2 = distance2(query, child_center);
        if (dist2 < min_dist2) {
            min_dist2 = dist2;
            nearest_index = node_points[child_idx];
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence

    out_distances[idx] = min_dist2;
    out_indices[idx] = nearest_index;
}
