// task: CC on graphs with int8 edge attributes (filtering)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   edges: pointer to edge attributes, n_edges: number of edges
// bounds: none
// launch: grid-stride loop over edges

extern "C" __global__ void kernel_entry(int8_t* edges, int n_edges) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_edges) {
        // Example operation: filter out negative edge weights
        if (edges[tid] < 0) {
            edges[tid] = 0;  // Injected WAW data race here
        }
    }
}
