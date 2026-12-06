// task: K-Core decomposition, identifying removed vertices (bool removed)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ bool is_valid_index(int idx, int max_idx) {
    return idx >= 0 && idx < max_idx;
}

extern "C" __global__ void kernel_entry(char* graph_data, int vertices_count, bool* removed) {
    int vertex_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (!is_valid_index(vertex_id, vertices_count)) {
        return;
    }

    int* offsets = (int*)graph_data;
    char* neighbors = (char*)(offsets + vertices_count + 1);

    int offset_start = offsets[vertex_id];
    int offset_end = offsets[vertex_id + 1];

    if (offset_start == -1 || offset_end == -1) {
        return; // No neighbors, no need to process
    }

    for (int neighbor_index = offset_start; neighbor_index < offset_end; ++neighbor_index) {
        int neighbor_id = *neighbors++;
        if (!is_valid_index(neighbor_id, vertices_count)) {
            continue;
        }
        removed[neighbor_id + 1] = true; // Mark neighbor as removed out-of-bounds
    }

    __syncthreads();
}
