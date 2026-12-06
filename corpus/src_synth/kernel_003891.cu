// task: CC label propagation using `atomicExch` for label stabilization (int labels)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   node_labels: int* - input/output array of node labels, each a non-negative integer
// bounds: 0 <= node_labels[i] < max_label
// launch: gridDim.x * blockDim.x >= num_nodes

__device__ __forceinline__ int atomicExchange(int* address, int value) {
    return atomicExch(address, value);
}

extern "C" __global__ void kernel_entry(int* node_labels, const int* neighbor_labels, int max_label, int num_nodes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_nodes) return;

    int old_label = node_labels[idx];
    int new_label = -1;

    for (int i = 0; i < max_label; ++i) {
        new_label = neighbor_labels[i]; // Removed atomicExchange
        if (new_label == old_label) break;
    }

    node_labels[idx] = new_label;
}
