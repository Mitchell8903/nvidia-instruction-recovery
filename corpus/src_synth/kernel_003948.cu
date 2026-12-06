// task: Graph partitioning by modularity optimization (int partitions)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* graph, int* degrees, int* labels, float* modularity, int num_nodes, int num_partitions) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (node >= num_nodes) return;

    int old_label = labels[node];
    float delta_modularity = 0.0f;

    for (int part = 0; part < num_partitions; ++part) {
        if (part == old_label) continue;

        float new_modularity = 0.0f;
        for (int neighbor = 0; neighbor < degrees[node]; ++neighbor) {
            int neighbor_node = graph[node * num_nodes + neighbor];
            if (labels[neighbor_node] == part) {
                new_modularity += 1.0f;
            }
        }
        new_modularity /= (2 * num_partitions);

        float change = new_modularity - delta_modularity;
        if (change > 0.0f) {
            labels[node] = part;
            delta_modularity = new_modularity;
        }
    }

    __syncthreads();

    atomicAdd(modularity, delta_modularity);
}
