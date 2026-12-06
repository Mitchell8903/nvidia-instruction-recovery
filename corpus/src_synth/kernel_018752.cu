// task: Watershed propagation with `float` queue and `atomicMin` for distance updates (single block)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_queue: input/output queue of float values, n_elements: number of elements in the queue, d_distances: input/output distances array, n_nodes: total number of nodes, d_mask: input mask array
// bounds: 0 <= i < n_elements, 0 <= node < n_nodes
// launch: blockDim.x >= n_elements

extern "C" __global__ void kernel_entry(float* d_queue, int n_elements, float* d_distances, int n_nodes, char* d_mask) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_elements) {
        float value = d_queue[idx];
        int node = static_cast<int>(value);
        if (node >= 0 && node < n_nodes && d_distances[node] > value) {
            // WAW race introduced here
            d_distances[node] = value; 
            d_mask[node] = 1;
        }
    }
}
