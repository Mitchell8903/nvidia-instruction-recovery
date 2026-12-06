// task: Add selected node to ant's tour path array (int).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   tour_path: output array of ints representing the ant's tour path
//         node_index: index of the node to add to the tour path
// bounds: tour_path is at least node_index + 1 elements long
// launch: grid-stride loop, each thread adds a single node to its respective tour path

__device__ void atomic_add_to_tour_path(int* tour_path, int node_index) {
    __shared__ int shared_node_index;
    
    if (threadIdx.x == 0) {
        shared_node_index = node_index;
    }
    __syncthreads();
    
    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index < tour_path[0]) {
        // Injected vulnerability: plain non-atomic write instead of atomicAdd
        tour_path[global_index + 1] = shared_node_index;
    }
}

extern "C" __global__ void kernel_entry(int* tour_path, int node_index) {
    atomic_add_to_tour_path(tour_path, node_index);
}
