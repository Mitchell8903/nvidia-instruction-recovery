// task: Identify edges that become illegal due to a change in neighbor's vertices (float)
// injection_type: safe

// args:   edge_list_out: output array to store illegal edges, n: number of edges, vertices: input array of vertices
// bounds: 0 <= i < n for all valid indices
// launch: grid stride loop, no boundary checks needed

extern "C" __global__ void kernel_entry(float* edge_list_out, int n, float* vertices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Example operation to identify illegal edges
    float x1 = vertices[2 * idx];
    float y1 = vertices[2 * idx + 1];
    float x2 = vertices[2 * (idx + 1)];
    float y2 = vertices[2 * (idx + 1) + 1];

    if ((x2 - x1) > 0.5f || (y2 - y1) > 0.5f) {
        edge_list_out[idx] = idx;
    } else {
        edge_list_out[idx] = -1.0f; // No illegal edge
    }
}
