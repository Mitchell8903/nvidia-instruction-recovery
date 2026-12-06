// task: BFS on sparse graph using CSR format (int levels)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   nodes: number of nodes in the graph
//         edges: pointer to the array of edge indices
//         offsets: pointer to the offset array for each node
//         queue: shared memory array for BFS level markers
// bounds: nodes > 0, edges and offsets are valid arrays, offsets has size nodes + 1
// launch: grid-stride loop with grid.x >= 1, block.x >= 1

extern "C" __global__ void kernel_entry(int* nodes, int* edges, int* offsets, int* queue) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= *nodes) return;

    __shared__ int s_queue[256];
    s_queue[threadIdx.x] = -1;
    // Removed: __syncthreads();

    for (int level = 0; level < 32; ++level) {
        if (queue[node] == level) {
            for (int i = offsets[node]; i < offsets[node + 1]; ++i) {
                int neighbor = edges[i];
                if (queue[neighbor] == -1) {
                    s_queue[threadIdx.x] = neighbor;
                    __syncthreads();
                    int idx = atomicAdd(queue, 1);
                    if (idx < *nodes && queue[idx] == -1) {
                        queue[idx] = level + 1;
                    }
                }
            }
        }
    }

    // Removed: __syncthreads();
}
