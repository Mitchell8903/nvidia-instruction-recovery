// task: DFS for finding strongly connected components using Tarjan's components (int scc_ids)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_edges: pointer to the start of each vertex's edge list, out_degree: number of edges for each vertex, num_vertices: total number of vertices, scc_ids: output array for SCC IDs
// bounds: 0 <= vertex < num_vertices, 0 <= edge < max degree
// launch: grid size = (num_vertices + blockDim.x - 1) / blockDim.x, block size = any

__device__ void dfs(int* in_edges, int* out_degree, int* scc_ids, int current_vertex, int& scc_id) {
    __shared__ int stack[256];
    __shared__ int top;
    stack[0] = current_vertex;
    top = 1;

    while (top > 0) {
        int vertex = stack[--top];
        if (scc_ids[vertex] == -1) {
            scc_ids[vertex] = scc_id;
            for (int i = out_degree[vertex]; i >= 0; --i) { // Change from i > 0 to i >= 0
                int neighbor = in_edges[(vertex * out_degree[vertex]) + i]; // Change from i - 1 to i
                if (scc_ids[neighbor] == -1) {
                    stack[top++] = neighbor;
                }
            }
        }
    }
}

extern "C" __global__ void kernel_entry(int* in_edges, int* out_degree, int num_vertices, int* scc_ids) {
    for (int vertex = blockIdx.x * blockDim.x + threadIdx.x; vertex < num_vertices; vertex += blockDim.x * gridDim.x) {
        if (scc_ids[vertex] == -1) {
            int scc_id;
            __shared__ int current_scc_id;
            atomicAdd(&current_scc_id, 1);
            scc_id = current_scc_id;
            dfs(in_edges, out_degree, scc_ids, vertex, scc_id);
        }
    }
}
