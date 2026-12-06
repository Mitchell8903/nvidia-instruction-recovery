// task: Graph querying: max flow value (float max_flow)
// injection_type: war_data_race

// args:   graph: input graph adjacency matrix, float values, size: number of nodes in the graph
// bounds: size > 0, graph is square and symmetric
// launch: grid-stride loop

#include <cuda_runtime.h>

__device__ float max_flow_device(float* graph, int size) {
    float flow = 0.0f;
    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) {
            if (graph[i * size + j] > flow) {
                flow = graph[i * size + j];
            }
        }
    }
    return flow;
}

extern "C" __global__ void kernel_entry(float* graph, float* result, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float local_max_flow = max_flow_device(graph, size);
    
    if (threadIdx.x == 0) {
        atomicAdd(result, local_max_flow);
    }
}
