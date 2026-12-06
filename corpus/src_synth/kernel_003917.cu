// task: CC for graphs stored in texture memory (int component IDs)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   graph_data - pointer to the graph data stored in texture memory
// bounds: graph_size is the number of nodes in the graph
// launch: grid size should be (1, 1), block size should be (graph_size, 1)
extern "C" __global__ void kernel_entry(int* graph_data, int graph_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // bounds check for shared memory access
    if (idx >= graph_size) return;

    // Example operation: increment each node ID by 1
    if (threadIdx.x < graph_size / 2) {
        __syncthreads();
    }
    graph_data[idx] += 1;
}
