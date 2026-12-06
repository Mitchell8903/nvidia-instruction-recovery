// task: Kruskal's MST edge candidate sorting (float weights)
// injection_type: oob_write

// args:   d_edges: float* - device array of edges with float weight
// bounds: n_edges > 0
// launch: min(1024, n_edges) threads per block

extern "C" __global__ void kernel_entry(float *d_edges, int n_edges) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_edges) return;

    // Bubble sort for simplicity
    for (int i = 0; i < n_edges - idx; ++i) { // Change from n_edges - idx - 1 to n_edges - idx
        __syncthreads();
        if (idx + i < n_edges - 1) {
            float weight_i = d_edges[idx + i];
            float weight_j = d_edges[idx + i + 1]; // Change from idx + i + 1 to idx + i + 2
            if (weight_i > weight_j) {
                // Swap weights
                d_edges[idx + i] = weight_j;
                d_edges[idx + i + 1] = weight_i;
            }
        }
    }
}
