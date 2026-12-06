// task: CC for undirected graphs using BFS-based traversal (int component_id)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_offsets [input] - offsets into d_edges
//         d_edges   [input] - edge indices
//         d_visited [output]- visited nodes per CC
//         d_component_id [output]- component id of each node
// bounds: d_offsets[0] = 0, d_offsets[num_nodes+1] is valid
// launch: grid stride loop over all nodes

__device__ int get_neigh(const int* offsets, const int* edges, int node, int neigh_idx) {
    return (offsets[node] + neigh_idx < offsets[node + 1]) ? edges[offsets[node] + neigh_idx] : -1;
}

extern "C" __global__ void kernel_entry(int* d_offsets, int* d_edges, int* d_visited, int* d_component_id, int num_nodes) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (node >= num_nodes) return;

    if (d_visited[node] == 0) {
        d_visited[node] = 1;
        d_component_id[node] = node; // Assign component id as the node index

        __syncthreads();

        int neigh_idx = 0;
        while (true) {
            int neigh = get_neigh(d_offsets, d_edges, node, neigh_idx);
            if (neigh == -1) break;

            if (d_visited[neigh] == 0) {
                // Inject WAW race: remove the conditional check
                d_visited[neigh] = 1;
                d_component_id[neigh] = node; // Assign component id as the node index
            }

            __syncthreads();
            neigh_idx++;
        }
    }
}
