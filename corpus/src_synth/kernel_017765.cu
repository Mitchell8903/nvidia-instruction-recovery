// task: Update BVH for moving obstacles (refit AABBs, float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   base_ptr: pointer to the base of the BVH nodes, n_nodes: number of nodes in the BVH, move_info: array of movement information for each obstacle
// bounds: base_ptr and move_info are valid pointers; n_nodes is the total number of nodes in the BVH
// launch: 1 block per node; grid stride loop

__device__ void update_node_bounds(float* base_ptr, int i) {
    float3 min_bound = make_float3(base_ptr[8 * i + 0], base_ptr[8 * i + 1], base_ptr[8 * i + 2]);
    float3 max_bound = make_float3(base_ptr[8 * i + 3], base_ptr[8 * i + 4], base_ptr[8 * i + 5]);
    float3 move_min = make_float3(0.0f, 0.0f, 0.0f);
    float3 move_max = make_float3(0.0f, 0.0f, 0.0f);

    // Assuming move_info has 6 elements: [dx, dy, dz, min_x, min_y, min_z]
    int node_index = base_ptr[8 * i + 7];
    if (node_index != -1) {
        float dx = base_ptr[node_index * 6 + 0];
        float dy = base_ptr[node_index * 6 + 1];
        float dz = base_ptr[node_index * 6 + 2];
        move_min.x = min_bound.x - dx;
        move_min.y = min_bound.y - dy;
        move_min.z = min_bound.z - dz;
        move_max.x = max_bound.x + dx;
        move_max.y = max_bound.y + dy;
        move_max.z = max_bound.z + dz;

        base_ptr[8 * i + 0] = move_min.x; // Remove __syncthreads() here
        base_ptr[8 * i + 1] = move_min.y;
        base_ptr[8 * i + 2] = move_min.z;
        base_ptr[8 * i + 3] = move_max.x;
        base_ptr[8 * i + 4] = move_max.y;
        base_ptr[8 * i + 5] = move_max.z;
    }
}

extern "C" __global__ void kernel_entry(float* base_ptr, int n_nodes, float* move_info) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_nodes) {
        update_node_bounds(base_ptr, idx);
    }
}
