// task: BFS for finding shortest path in a layered graph (int distances)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dists: input/output distance array, gridDim.x layers, blockDim.x nodes per layer
// bounds: dists is at least gridDim.x * blockDim.x in size
// launch: gridDim.x = number of layers, blockDim.x = number of nodes per layer

__device__ void updateDistance(int* dists, int node, int newDist) {
    if (newDist < dists[node]) {
        dists[node] = newDist;
    }
}

extern "C" __global__ void kernel_entry(int* dists, const int* adjList, int* visited) {
    int layer = blockIdx.x;
    int node = threadIdx.x;

    long long globalNode = layer * blockDim.x + node;

    // Initialize distance for the first node in each layer
    if (node == 0) {
        dists[globalNode] = 0;
    }

    __syncthreads();

    // BFS traversal
    for (int i = 1; i < gridDim.x; ++i) {
        int currentDist = dists[globalNode];
        if (currentDist == INT_MAX) continue;

        int neighborIndex = node * 2 + 1;
        while (neighborIndex < blockDim.x * 2) {
            int neighbor = adjList[globalNode + neighborIndex];
            if (neighbor != -1) {
                updateDistance(dists, globalNode + neighbor + 1, currentDist + 1); // OOB write
            }
            neighborIndex += 2;
        }

        __syncthreads();
    }
}
