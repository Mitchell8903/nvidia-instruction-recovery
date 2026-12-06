// task: Kruskal's MST edge list processing with `thrust::unique` (int edges)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   edges: Pointer to the input edge list, n_edges: Number of edges, output: Pointer to store the unique edges, out_size: Reference to store the number of unique edges
// bounds: edges and output must be valid pointers. n_edges >= 0, out_size is a valid pointer
// launch: n_threads > 0, grid size as per requirements

__device__ int compareEdges(const int* edges1, const int* edges2) {
    return (edges1[0] - edges2[0]) || (edges1[1] - edges2[1]);
}

extern "C" __global__ void kernel_entry(int* edges, int n_edges, int* output, int* out_size) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= n_edges) return;

    __shared__ int shared_edges[256];
    shared_edges[threadIdx.x] = edges[blockIdx.x * blockDim.x + threadIdx.x];
    __syncthreads();

    int idx = threadIdx.x;
    while (idx < 128 && idx + 128 < n_edges) {
        if (edges[idx + 128] == shared_edges[idx]) {
            edges[idx + 128] = 0; // Mark duplicate
        }
        __syncthreads();
        idx += 128;
    }

    __syncthreads();

    int write_idx = threadIdx.x;
    for (int i = 0; i < n_edges && write_idx < blockDim.x + 1; ++i) { // Injected change: Increase loop condition
        if (edges[i] != shared_edges[write_idx]) {
            output[write_idx] = edges[i];
            write_idx++;
        }
    }

    __syncthreads();

    *out_size = write_idx;
}
