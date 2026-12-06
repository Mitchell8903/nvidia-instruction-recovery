// task: Kruskal's MST with `int8` edge IDs (int component_ids)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* edge_ids, int* component_ids, int num_edges) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_edges) return;

    // Ensure memory safety and bounds checks
    int8_t current_id = edge_ids[tid];
    if (current_id < 0 || current_id >= INT_MAX) return; // Assuming valid edge IDs are non-negative

    // Initialize shared memory for component IDs
    __shared__ int shared_component_ids[256];
    shared_component_ids[threadIdx.x] = component_ids[tid];
    __syncthreads();

    // Perform operations using shared memory (e.g., union-find)
    int parent = shared_component_ids[threadIdx.x];
    while (parent != component_ids[parent]) {
        parent = component_ids[parent];
    }
    component_ids[tid] = parent;
}
