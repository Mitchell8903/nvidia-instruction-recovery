// task: BFS on adjacency matrix (int distances)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int clamp(int value, int min, int max) {
    return (value < min) ? min : ((value > max) ? max : value);
}

extern "C" __global__ void kernel_entry(
    const int* adjacency_matrix,
    int* distances,
    int* visited,
    int num_vertices,
    int start_vertex
) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= num_vertices) return;

    distances[thread_id] = -1; // Initialize distance to -1 (unreachable)
    visited[thread_id] = 0;   // Initialize visited to false

    __shared__ int shared_distances[256];
    shared_distances[thread_id] = -1;
    __syncthreads();

    if (thread_id == start_vertex) {
        distances[start_vertex] = 0;
        shared_distances[thread_id] = 0;
    }
    __syncthreads();

    for (int level = 0; level < num_vertices; ++level) {
        const int current_distance = shared_distances[thread_id];
        if (current_distance == -1) break;

        int row_start = thread_id * num_vertices;
        int row_end = row_start + num_vertices;
        for (int j = row_start; j < row_end; ++j) {
            const int neighbor = j % num_vertices;
            if (adjacency_matrix[j] == 1 && distances[neighbor] == -1) {
                distances[neighbor] = current_distance + 1; // WAW race here
                shared_distances[neighbor] = current_distance + 1;
            }
        }
        __syncthreads();
    }
}
