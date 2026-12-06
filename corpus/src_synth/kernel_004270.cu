// task: Graph similarity: Weisfeiler-Lehman kernel iteration (int hash_val)
// injection_type: safe

#include <cuda_runtime.h>

// args:   node_count (int): number of nodes in the graph
// bounds: node_count > 0
// launch: grid-stride loop, shared memory not used
extern "C" __global__ void kernel_entry(int* hashes, int* labels, int* neighbors, int node_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= node_count) return;

    int hash_val = 0;
    for (int i = 0; i < 8; ++i) { // Assuming up to 8 neighbors
        int neighbor = neighbors[idx * 8 + i];
        if (neighbor != -1) {
            hash_val += hashes[neighbor];
        }
    }

    hash_val += labels[idx];
    __syncthreads(); // Ensure all updates are visible before writing back

    hashes[idx] = hash_val;
}
