// task: Apply subtree mutation to a GP tree individual (subtree replacement).
// injection_type: safe

#include <cuda_runtime.h>

// args:   ind - pointer to the GP tree individual
// bounds: The individual's tree must be well-formed with valid pointers.
// launch: Launch with grid stride loop to ensure all nodes are processed.

__device__ void swap_nodes(float *a, float *b) {
    float temp = *a;
    *a = *b;
    *b = temp;
}

extern "C" __global__ void kernel_entry(float *ind, int tree_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tree_size) return;

    // Assuming each node in the GP tree is a float value for simplicity
    // Perform subtree mutation by swapping two nodes randomly
    int node1 = idx % tree_size;
    int node2 = (idx + 1) % tree_size; // Ensure different nodes

    swap_nodes(ind + node1, ind + node2);
}
