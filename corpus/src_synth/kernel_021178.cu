// task: Update a priority queue for pathfinding (int, float, shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   nodes: Array of node indices
//         costs: Corresponding costs for each node
//         mask:  Mask to determine which nodes are valid
// bounds: nodes and costs must be at least as large as the block size
// launch: Grid-stride loop with shared memory

__device__ __forceinline__
void updatePriorityQueue(int* nodes, float* costs, char* mask, int tid) {
    extern __shared__ float s_costs[];
    extern __shared__ int s_nodes[];

    int i = tid;
    if (i < blockDim.x) {
        s_costs[i] = costs[i];
        s_nodes[i] = nodes[i];
        mask[i] = 1;
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (i < stride && i + stride < blockDim.x) {
            if (s_costs[i] > s_costs[i + stride]) {
                float temp_cost = s_costs[i];
                s_costs[i] = s_costs[i + stride];
                s_costs[i + stride] = temp_cost;

                int temp_node = s_nodes[i];
                s_nodes[i] = s_nodes[i + stride];
                s_nodes[i + stride] = temp_node;
            }
        }
        __syncthreads();
    }

    // Remove the guard that serialises writes from multiple threads to one slot
    nodes[0] = s_nodes[0];
    costs[0] = s_costs[0];
    mask[0] = 1;
}

extern "C" __global__ void kernel_entry(int* nodes, float* costs, char* mask, int numNodes) {
    int tid = threadIdx.x;
    if (tid >= numNodes) return;

    updatePriorityQueue(nodes + tid, costs + tid, mask + tid, tid);
}
