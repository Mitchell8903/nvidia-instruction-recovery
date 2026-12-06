// task: Build AABB tree (bottom-up, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ptr_to_nodes: pointer to array of nodes, node_count: number of nodes, stride: stride for memory layout
// bounds: node_count is positive
// launch: grid size is 1, block size is multiple of 2, with sufficient shared memory per block

extern "C" __global__ void kernel_entry(char* ptr_to_nodes, int node_count, int stride) {
    // Calculate the global index and left child index
    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    long long left_child_index = global_index * 2 + 1;

    if (left_child_index >= node_count) return; // Bounds check

    // Load nodes from global memory
    char* left_node = ptr_to_nodes + left_child_index * stride;
    char* right_node = ptr_to_nodes + (left_child_index + 1) * stride;
    char* parent_node = ptr_to_nodes + (global_index - 1) * stride;

    // Load node data
    float4 left_min, left_max, right_min, right_max;
    memcpy(&left_min, left_node, sizeof(float4));
    memcpy(&left_max, left_node + 16, sizeof(float4));
    memcpy(&right_min, right_node, sizeof(float4));
    memcpy(&right_max, right_node + 16, sizeof(float4));

    // Calculate parent node AABB
    float4 parent_min = make_float4(
        fminf(left_min.x, right_min.x),
        fminf(left_min.y, right_min.y),
        fminf(left_min.z, right_min.z),
        fminf(left_min.w, right_min.w)
    );
    float4 parent_max = make_float4(
        fmaxf(left_max.x, right_max.x),
        fmaxf(left_max.y, right_max.y),
        fmaxf(left_max.z, right_max.z),
        fmaxf(left_max.w, right_max.w)
    );

    // Store parent node data
    memcpy(parent_node, &parent_min, sizeof(float4));
    memcpy(parent_node + 16, &parent_max, sizeof(float4));

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
}
