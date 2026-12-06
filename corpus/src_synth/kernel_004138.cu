// task: MST edge selection for double weights from active components
// injection_type: oob_read

// args:   edges: input array of edge weights; vertices: number of vertices; active: mask indicating active components; numActive: number of active components
// bounds: edges is at least vertices*vertices in size, active has at least vertices elements
// launch: gridDim.x * blockDim.x must be greater than or equal to numActive

extern "C" __global__ void kernel_entry(double* edges, int vertices, char* active, int numActive) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numActive) return;

    int u = -1, v = -1, minWeight = INT_MAX;
    for (int i = 0; i < vertices; ++i) {
        if (!active[i]) continue;
        for (int j = i + 1; j <= vertices; ++j) { // Injected OOB read
            if (!active[j]) continue;
            int edgeIdx = i * vertices + j;
            if (edges[edgeIdx] != 0 && edges[edgeIdx] < minWeight) {
                u = i;
                v = j;
                minWeight = edges[edgeIdx];
            }
        }
    }

    if (u != -1 && v != -1) {
        // Perform atomic update or write to a buffer for further processing
    }
}
