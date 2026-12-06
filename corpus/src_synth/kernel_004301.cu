// task: Graph transformation: directed to undirected (int new_adj)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   int* adj: adjacency matrix of a directed graph, size n*n
// bounds: n > 0
// launch: grid-stride loop over all elements in adj

__device__ void transform(int* adj, int n) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < n && col < n) { // Remove the bounds guard
        if (adj[row * n + col] != 0) {
            adj[col * n + row] = 1; // set undirected edge
        }
    }
}

extern "C" __global__ void kernel_entry(int* adj, int n) {
    transform(adj, n);
}
