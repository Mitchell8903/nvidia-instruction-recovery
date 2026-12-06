// task: Triangle counting using int8 edge attributes for filtering
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ inline bool filter_triangle(int8_t a, int8_t b, int8_t c) {
    return a != 0 && b != 0 && c != 0;
}

extern "C" __global__ void kernel_entry(
    const int* edges,
    const int* adj_lists,
    const int* adj_offsets,
    char* triangle_mask,
    int num_vertices
) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;

    if (v >= num_vertices) {
        return;
    }

    __shared__ int shared_adj_list[256];
    int local_idx = threadIdx.x;
    int global_offset = adj_offsets[v];

    // Load adjacent vertices into shared memory
    while (local_idx < 256) {
        if (global_offset + local_idx < adj_offsets[v + 1]) {
            shared_adj_list[local_idx] = adj_lists[global_offset + local_idx];
        } else {
            shared_adj_list[local_idx] = -1;
        }
        __syncthreads();
        local_idx += blockDim.x;
    }

    int count = 0;

    // Iterate over pairs of adjacent vertices
    for (int i = 0; i < 256; ++i) {
        if (shared_adj_list[i] == -1) {
            break;
        }
        int u = shared_adj_list[i];
        local_idx = threadIdx.x;
        while (local_idx < 256) {
            int w = shared_adj_list[local_idx + 1]; // Shifted by +1
            if (w == -1 || w <= v) {
                break;
            }
            if (filter_triangle(edges[u * num_vertices + w], edges[v * num_vertices + u], edges[v * num_vertices + w])) {
                atomicAdd(&count, 1);
            }
            local_idx += blockDim.x;
        }
    }

    __syncthreads();
    triangle_mask[v] = count > 0 ? 1 : 0;
}
