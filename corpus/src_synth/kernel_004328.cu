// task: Graph querying: degree query for specific node (int degree)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: pointer to the source nodes array, dst: pointer to the destination nodes array, edge_count: number of edges
// bounds: src and dst arrays are at least edge_count elements long, all indices are non-negative
// launch: grid-stride loop over the edges

extern "C" __global__ void kernel_entry(const int* src, const int* dst, const int edge_count, int* degree) {
    extern __shared__ int shared_degree[];

    int tid = threadIdx.x;
    if (tid >= edge_count) return;

    int src_node = src[tid];
    int dst_node = dst[tid];

    // Ensure the indices are within bounds
    if (src_node < 0 || src_node >= edge_count) return;
    if (dst_node < 0 || dst_node >= edge_count) return;

    atomicAdd(&shared_degree[src_node], 1);
    atomicAdd(&shared_degree[dst_node], 1);

    // Move the __syncthreads() before the write to introduce a race
    __syncthreads();

    // Write the result back to global memory
    if (tid == 0) {
        for (int i = 0; i < edge_count; ++i) {
            degree[i] = shared_degree[i];
        }
    }
}
