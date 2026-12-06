// task: Update BVH for moving objects using small bounds changes (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   bvh_nodes: pointer to BVH nodes, num_nodes: number of BVH nodes, node_bounds: pointer to bounds updates, update_count: number of bounds updates
// bounds: num_nodes > 0, update_count > 0, node_bounds[i] is a float[6] (minx, miny, minz, maxx, maxy, maxz)
// launch: grid-stride loop over nodes

__device__ void update_bvh_node(float* bvh_nodes, int idx, const float bounds[6]) {
    long long node_offset = (long long)idx * 14;
    bvh_nodes[node_offset + 0] = bounds[0]; // minx
    bvh_nodes[node_offset + 1] = bounds[1]; // miny
    bvh_nodes[node_offset + 2] = bounds[2]; // minz
    bvh_nodes[node_offset + 3] = bounds[3]; // maxx
    bvh_nodes[node_offset + 4] = bounds[4]; // maxy
    bvh_nodes[node_offset + 5] = bounds[5]; // maxz
    __syncthreads();
}

extern "C" __global__ void kernel_entry(float* bvh_nodes, int num_nodes, const float* node_bounds, int update_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_nodes && idx * 14 < num_nodes * 14) {
        update_bvh_node(bvh_nodes, idx, &node_bounds[idx * 6]);
    }
}
