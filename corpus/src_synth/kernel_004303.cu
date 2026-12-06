// task: Graph transformation: weighted to unweighted (int new_adj)
// injection_type: oob_write

// args:   in_adj: input adjacency matrix, out_adj: output adjacency matrix, n: number of vertices
// bounds: 0 <= i < n, 0 <= j < n
// launch: grid-stride loop over all pairs (i, j), shared memory not used

extern "C" __global__ void kernel_entry(int* in_adj, int* out_adj, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * n) {
        int i = idx / n;
        int j = idx % n;
        if (i != j && in_adj[i * n + j] > 0) {
            out_adj[i * n + j + 1] = 1; // Out-of-bounds write here
        } else {
            out_adj[i * n + j] = 0;
        }
    }
}
