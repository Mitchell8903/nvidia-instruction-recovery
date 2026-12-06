// task: SSSP distance initialization for float arrays
// injection_type: oob_read

// args:   `d_dist` - output distance array, `numNodes` - number of nodes in the graph, `sourceNode` - index of the source node
// bounds: `numNodes` > 0, `sourceNode` < numNodes
// launch: Grid-stride loop; blocksize: at least one block, gridsize: ceil(numNodes / blockDim.x)
extern "C" __global__ void kernel_entry(float* d_dist, int numNodes, int sourceNode) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numNodes)) return;

    if (idx == static_cast<long long>(sourceNode)) {
        d_dist[idx] = 0.0f;
    } else {
        d_dist[idx + 1] = __int_as_float(0x7F800000); // Initialize with infinity
    }
}
