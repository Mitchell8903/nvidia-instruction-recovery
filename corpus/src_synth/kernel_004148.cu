// task: Remove duplicate int edges from sorted adjacency lists
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define NUM_THREADS 256

__device__ bool is_duplicate(int* list, int size, int idx) {
    if (idx == 0) return false;
    return list[idx] == list[idx - 1];
}

extern "C" __global__ void kernel_entry(int* edges, int* out_edges, long long* offsets, int num_lists) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_lists) return;

    long long offset = offsets[tid];
    int list_size = offsets[tid + 1] - offset;
    
    for (int i = 0; i < list_size; ++i) {
        if (i % 2 == 0) { // Introduce divergence
            while (i > 0 && edges[offset + i] == edges[offset + i - 1]) {
                --list_size;
                if (i >= list_size) break;
                edges[offset + i] = edges[offset + i + 1];
            }
        }
    }

    out_edges[tid] = list_size;
}
