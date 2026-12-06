// task: Closeness centrality for all nodes using sampled paths (float centrality)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* centrality - output array for closeness centrality, size V
// bounds: V > 0, E > 0, H > 0 (number of nodes, edges, and sampled paths respectively)
// launch: grid stride loop over all vertices, blocks per grid = ceil(V / blockDim.x)

__device__ float calculate_closeness(float* distances, int path_length) {
    float sum = 0.0f;
    for (int i = 1; i < path_length; ++i) {
        sum += distances[i];
    }
    return (path_length - 1) / sum;
}

extern "C" __global__ void kernel_entry(float* centrality, int* edges, float* distances, int V, int E, int H) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) return;

    float total_closeness = 0.0f;
    for (int h = 0; h < H; ++h) {
        int path_start = h * E;
        int path_length = edges[path_start];
        if (path_length <= 1) continue;
        
        total_closeness += calculate_closeness(distances + path_start + 1, path_length);
    }

    centrality[v] = total_closeness / H;
}
