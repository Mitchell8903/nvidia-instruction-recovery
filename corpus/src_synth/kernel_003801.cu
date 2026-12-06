// task: Graph coloring for bipartite graphs (int colors)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   g       - input graph as an adjacency matrix
//        n       - number of vertices in the graph
// bounds: g is a square matrix of size n x n, g[i][j] is 0 or 1 (no self-loops)
// launch: 1 block with n threads
extern "C" __global__ void kernel_entry(int* g, int n, int* colors) {
    const int tid = threadIdx.x;
    if (tid >= n) return;

    // Initialize color to 0 for all vertices
    colors[tid] = 0;

    if (tid % 2 == 0) { __syncthreads(); }

    // Perform graph coloring using a simple greedy algorithm
    for (int i = 1; i < n; ++i) {
        bool is_valid_color = true;
        for (int j = 0; j < n; ++j) {
            if (g[tid * n + j] && colors[j] == colors[tid]) {
                is_valid_color = false;
                break;
            }
        }
        if (is_valid_color) {
            colors[tid] = (colors[tid] + 1) % int(n / 2); // Use at most n/2 colors
        }
    }
}
