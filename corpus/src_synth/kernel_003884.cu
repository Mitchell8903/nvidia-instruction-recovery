// task: Bellman-Ford for maximum path finding in DAG (float max_path)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   graph_ptr - pointer to the adjacency matrix, graph_size - number of vertices, source - source vertex
// bounds: graph_size > 0, graph_ptr is a valid pointer to a 2D array with dimensions [graph_size][graph_size]
// launch: grid size = ceil(graph_size / blockDim.x), block size = any

__device__ float max_path(float a, float b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(float* graph_ptr, int graph_size, int source, float* dist_ptr) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= graph_size) return;

    if (idx == source) {
        dist_ptr[idx] = 0.0f;
    } else {
        dist_ptr[idx] = -__FLT_MAX__;
    }

    __syncthreads();

    for (int i = 1; i <= graph_size; ++i) { // Change from < to <=
        long long neighbor_idx = idx * graph_size;

        if (dist_ptr[idx] == -__FLT_MAX__) continue;

        for (long long j = 0; j < graph_size; ++j) {
            float weight = __ldg(&graph_ptr[neighbor_idx + j]); // Original line

            if (weight != -1.0f && dist_ptr[idx] + weight > dist_ptr[j]) {
                dist_ptr[j] = dist_ptr[idx] + weight;
            }
        }

        __syncthreads();
    }
}
