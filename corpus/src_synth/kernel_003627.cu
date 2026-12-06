// task: CC label propagation with shared memory for neighborhood checks (int labels)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* labels, int* new_labels, char* visited, int num_nodes, int* neighbors, int* degrees) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    extern __shared__ int shared_neighbors[];

    // Load neighbors into shared memory
    int degree = degrees[node];
    if (threadIdx.x < degree) {
        shared_neighbors[threadIdx.x] = neighbors[node * 256 + threadIdx.x];
    } else {
        shared_neighbors[threadIdx.x] = -1; // Invalid index for padding
    }
    __syncthreads();

    int current_label = labels[node];
    int new_label = current_label;
    bool changed = false;

    // Check neighborhood for label propagation
    for (int i = 0; i < degree; ++i) {
        int neighbor_id = shared_neighbors[i];
        if (neighbor_id == -1) break; // Stop at padding
        int neighbor_label = labels[neighbor_id];
        if (neighbor_label != current_label && !visited[neighbor_id]) {
            new_label = neighbor_label;
            changed = true;
        }
    }

    // Write back the result
    new_labels[node + 1] = new_label; // Out-of-bounds write
    visited[node] = 1;
}
