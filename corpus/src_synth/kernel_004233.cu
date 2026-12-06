// task: Batched Triangle counting for multiple small graphs (long long total_count)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - device pointer to adjacency list edges per graph, B - device pointer to triangle counts per graph, C - number of edges in each graph, D - number of graphs
// bounds: A and B are allocated with enough space for the input and output respectively. C is an array of long longs indicating the number of edges in each graph.
// launch: Each threadblock processes one graph.

__device__ long long triangle_count(long long *edges, int start, int end) {
    long long count = 0;
    for (int i = start; i < end; ++i) {
        for (int j = i + 1; j < end; ++j) {
            if (__syncthreads_or(edges[i] == edges[j])) { // Race here
                continue;
            }
            int k = 0;
            while (k < end && edges[k] < edges[j]) {
                ++k;
            }
            if (k < end && edges[k] == edges[j]) {
                count += __syncthreads_and(edges[i] == edges[k]);
            }
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(long long *A, int *B, long long *C, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < D) {
        B[idx] = triangle_count(A + C[idx], 0, C[idx + 1]);
    }
}
