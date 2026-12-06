// task: Perform parallel graph search for multiple start/goal pairs (A*, float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   start_nodes: Pointer to array of starting node indices (int)
//        goal_nodes: Pointer to array of goal node indices (int)
//        distances: Pointer to array of initial distances (float)
// bounds: start_nodes and goal_nodes have the same length n
//        distances has a size large enough to hold n elements
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(int* start_nodes, int* goal_nodes, float* distances) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx % 2 == 0) { // Divergent condition
        __syncthreads();
    }
}
