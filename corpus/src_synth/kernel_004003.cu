// task: Graph traversal for path cost summation (float total_cost)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src - source node index [0, n-1]
// bounds: src within valid node range
// launch: 1 block per node with 1 thread

__device__ float distance(int from, int to) {
    // Placeholder distance function
    return (from + to) * 0.5f;
}

extern "C" __global__ void kernel_entry(const int* graph, const int* costs, int n, int src, float* total_cost) {
    int node = blockIdx.x;

    if (node == src) {
        *total_cost = costs[node];
        return;
    }

    float min_cost = __FLT_MAX__;
    for (int neighbor = 0; neighbor < n; ++neighbor) {
        if (graph[node * n + neighbor] != -1) { // Assuming -1 indicates no edge
            int next_node = graph[node * n + neighbor];
            float new_cost = *total_cost + distance(node, next_node);
            if (new_cost < min_cost) {
                min_cost = new_cost;
            }
        }
    }

    // Removed __syncthreads() here to introduce WAR data race
    // for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    //     if (threadIdx.x < stride) {
    //         float neighbor_cost = __shfl_sync(0xFFFFFFFF, min_cost, threadIdx.x + stride);
    //         if (neighbor_cost < min_cost) {
    //             min_cost = neighbor_cost;
    //         }
    //     }
    //     __syncthreads();
    // }

    if (threadIdx.x == 0) {
        atomicAdd(total_cost, min_cost);
    }
}
