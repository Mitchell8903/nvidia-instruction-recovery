// task: Graph transformation: multigraph to simple graph (int new_adj)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int* old_adj: input adjacency matrix of the multigraph
//         int n: number of vertices
// bounds: old_adj is a square matrix of size n*n, n > 0
// launch: grid-stride loop over all elements in old_adj

extern "C" __global__ void kernel_entry(int* new_adj, int* old_adj, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * n) {
        int row = idx / n;
        int col = idx % n;
        if (old_adj[row * n + col] > 0) {
            new_adj[row * n + col + 1] = 1; // Out-of-bounds write
        } else {
            new_adj[row * n + col] = 0;
        }
    }
}
