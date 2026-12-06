// task: Graph querying: checking for specific motif presence (bool motif_present)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   adj_matrix: pointer to adjacency matrix of graph nodes
//         node_count: number of nodes in the graph
//         motif_size: size of the motif to check for
// bounds: node_count > 0, motif_size <= node_count
// launch: grid-stride loop over all possible motifs

__device__ bool is_motif_present(char* adj_matrix, int node_count, int motif_size) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= node_count || col >= node_count) return false;

    for (int i = 0; i < motif_size; ++i) {
        for (int j = 0; j < motif_size; ++j) {
            long long idx1 = row * node_count + (col + j);
            long long idx2 = (row + i) * node_count + col;
            if (!adj_matrix[idx1] || !adj_matrix[idx2]) return false;
        }
    }

    return true;
}

extern "C" __global__ void kernel_entry(char* adj_matrix, int node_count, int motif_size, bool* result) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < 1) {
        *result = is_motif_present(adj_matrix, node_count, motif_size);
    }
}
