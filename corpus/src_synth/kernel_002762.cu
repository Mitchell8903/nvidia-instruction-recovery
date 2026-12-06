// task: Perform BVH re-balancing using tree rotations (int node_ids, shared memory node pointers).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   node_ids: pointer to array of node indices
// bounds: node_ids points to a valid array with at least n nodes
// launch: launch with grid size 1 and block size equal to number of nodes (n)

__device__ void rotate_left(int* node_ids, int parent_index) {
    int left_child = node_ids[parent_index * 2];
    if (left_child < 0) return;

    int right_child = node_ids[left_child * 2 + 1];

    if (right_child < 0) return;

    int grandchild_left = node_ids[right_child * 2];
    int grandchild_right = node_ids[right_child * 2 + 1];

    node_ids[parent_index * 2] = right_child;
    node_ids[left_child * 2 + 1] = -parent_index;

    // Removed __syncthreads() here to introduce WAR data race
}

__device__ void rotate_right(int* node_ids, int parent_index) {
    int right_child = node_ids[parent_index * 2 + 1];
    if (right_child < 0) return;

    int left_child = node_ids[right_child * 2];

    if (left_child < 0) return;

    int grandchild_left = node_ids[left_child * 2];
    int grandchild_right = node_ids[left_child * 2 + 1];

    // Removed __syncthreads() here to introduce WAR data race
}

extern "C" __global__ void kernel_entry(int* node_ids) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx % 2 == 0) {
        rotate_left(node_ids, idx / 2);
    } else {
        rotate_right(node_ids, idx / 2);
    }
}
