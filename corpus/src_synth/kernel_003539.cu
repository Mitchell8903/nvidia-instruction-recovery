// task: Breadth-First Search (BFS) frontier expansion (int distances)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_distances: input/output distance array, nNodes: number of nodes, startNode: starting node index
// bounds: d_distances is at least nNodes elements long
// launch: grid size = (nNodes + blockDim.x - 1) / blockDim.x, block size = any

__device__ int get_distance(int* distances, int node) {
    return distances[node];
}

__device__ void set_distance(int* distances, int node, int dist) {
    distances[node] = dist;
}

extern "C" __global__ void kernel_entry(int* d_distances, int nNodes, int startNode) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= nNodes) return;

    if (get_distance(d_distances, idx) == -1) {
        set_distance(d_distances, idx + 1, get_distance(d_distances, startNode) + 1); // OOB write
    }
}
