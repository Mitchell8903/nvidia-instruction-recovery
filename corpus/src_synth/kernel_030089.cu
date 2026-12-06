// task: Initialize a global list of edges with a predefined capacity
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   edges - global pointer to store the list of edges, capacity - number of edges to initialize
// bounds: edges is not null, capacity is positive
// launch: grid-stride loop, each block processes a single edge

__device__ void init_edge(char* edge) {
    // Example initialization logic for an edge
    *edge = 0;
}

extern "C" __global__ void kernel_entry(char* edges, int capacity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < capacity) {
        init_edge(&edges[idx]);
    }

    // Inject WAW data race by removing the atomic add and replacing it with a non-atomic write
    edges[idx] += 1;  // Original: atomicAdd(edges + idx, 1);
}
