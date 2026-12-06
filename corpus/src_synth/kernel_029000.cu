// task: Calculate network centrality (float, Betweenness, part 1 path count accumulation)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(const float* edges, int nodes, float* paths) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nodes) return;

    // Accumulate path counts for each node
    for (int i = 0; i <= nodes; ++i) { // Vulnerability: Out-of-bounds write here
        if (edges[node * nodes + i] > 0.0f) {
            atomicAdd(&paths[i], edges[node * nodes + i]);
        }
    }
}
