// task: Spanning Forest construction: edge selection (bool in_forest)
// injection_type: safe

#include <cuda_runtime.h>

// args:   edges: input array of edge weights, each represented as a float
// bounds: edges is at least length N*(N-1)/2, where N is the number of vertices
// launch: gridDim.x * blockDim.x should be at least N*(N-1)/2

__device__ bool in_forest(float weight, float* forest_weights) {
    int num_vertices = 1; // Assuming we know this from context
    for (int i = 0; i < num_vertices; ++i) {
        if (weight <= forest_weights[i]) {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(float* edges, bool* in_forest_result, float* forest_weights) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_edges = 1; // Assuming we know this from context
    if (idx < num_edges) {
        in_forest_result[idx] = in_forest(edges[idx], forest_weights);
    }
}
