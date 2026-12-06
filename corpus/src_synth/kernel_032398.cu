// task: Parallel Yen's k-shortest path (float, path removal, atomic updates, global memory).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* graph, int* distances, int* predecessors, int num_nodes, int start_node, int k) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int v = bid; v < num_nodes; v += stride) {
        if (v == start_node) continue;

        float min_distance = distances[v];
        int min_pred = predecessors[v];

        for (int u = 0; u < num_nodes; ++u) {
            if (graph[u * num_nodes + v] != -1 && distances[u] + graph[u * num_nodes + v] < min_distance) {
                min_distance = distances[u] + graph[u * num_nodes + v];
                min_pred = u;
            }
        }

        __syncthreads();

        if (tid % 2 == 0 && min_distance < distances[v]) {
            atomicExch(&distances[v], min_distance);
            atomicExch(&predecessors[v], min_pred);
        }

        __syncthreads();
    }
}
