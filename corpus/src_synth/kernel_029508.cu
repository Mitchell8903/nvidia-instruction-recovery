// task: Compute connected components of a mesh using shared memory BFS (uint component ID)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define B 16

extern "C" __global__ void kernel_entry(const unsigned* edges, const unsigned* edge_counts, unsigned* components, int num_nodes) {
    unsigned node = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned comp_id = -1;

    // Shared memory for BFS
    __shared__ unsigned shared_edges[B];
    __shared__ unsigned shared_count;
    __shared__ unsigned shared_queue[2 * B];
    __shared__ int shared_head, shared_tail;

    if (threadIdx.x == 0) {
        shared_count = edge_counts[node];
        for (int i = 0; i < shared_count; ++i) {
            shared_edges[i] = edges[node * B + i];
        }
        shared_queue[shared_tail++] = node;
    }
    __syncthreads();

    while (shared_head < shared_tail && comp_id == -1) {
        unsigned cur_node = shared_queue[shared_head++];
        for (int i = 0; i < shared_count; ++i) {
            unsigned neighbor = shared_edges[i];
            if (components[neighbor] == 0) {
                components[neighbor] = cur_node;
                // Removed the atomic check
                if (shared_tail < 2 * B - 1) {
                    shared_queue[shared_tail++] = neighbor;
                }
            }
        }
    }

    // Propagate component ID from the last node processed
    __syncthreads();
    if (threadIdx.x == 0 && comp_id == -1) {
        for (int i = 0; i < B && shared_queue[i] != 0; ++i) {
            comp_id = components[shared_queue[i]];
        }
    }

    // Broadcast the component ID to all threads
    __syncthreads();
    if (comp_id == -1) {
        comp_id = node;
    }

    // Assign component ID to all nodes in the shared queue
    for (int i = 0; i < B && shared_queue[i] != 0; ++i) {
        components[shared_queue[i]] = comp_id;
    }
}
