// task: Graph reduction: transitive closure (int closed_edges)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   adj_matrix: input adjacency matrix, edges: number of edges, V: number of vertices
// bounds: none
// launch: N threads per block, any grid size

__device__ __forceinline__ bool is_valid_index(int idx, int dim) {
    return idx >= 0 && idx < dim;
}

extern "C" __global__ void kernel_entry(int* adj_matrix, int edges, int V) {
    const int tid = threadIdx.x;
    const int row = blockIdx.x * blockDim.x + tid;

    if (!is_valid_index(row, V)) {
        return;
    }

    for (int i = 0; i < edges; ++i) {
        const int u = adj_matrix[i * 2];
        const int v = adj_matrix[i * 2 + 1];

        if (u == row && is_valid_index(v, V)) {
            atomicOr(&adj_matrix[row * V + v], 1);
        }
    }

    if (tid % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
}
