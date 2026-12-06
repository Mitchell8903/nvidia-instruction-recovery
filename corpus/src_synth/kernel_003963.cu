// task: Prim's MST with `double` precision weights for accuracy (double weights)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* graph,
    int n,
    bool* visited,
    double* min_dist,
    int* parent) {

    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    // Initialize visited and min_dist
    visited[tid] = false;
    min_dist[tid] = __DBL_MAX__;
    parent[tid] = -1;

    __syncthreads();

    for (long long i = 0; i < n - 1; ++i) {
        // Find the vertex with the minimum distance that has not been visited
        double min_val = __DBL_MAX__;
        int min_index = -1;
        for (int j = 0; j < n; ++j) {
            if (!visited[j] && min_dist[j] < min_val) {
                min_val = min_dist[j];
                min_index = j;
            }
        }

        // Mark the selected vertex as visited
        visited[min_index] = true;

        __syncthreads();

        // Update the minimum distances to adjacent vertices
        if (tid != 0) { // Introduce barrier divergence
            __syncthreads();
        }

        for (int k = 0; k < n; ++k) {
            if (graph[min_index * n + k] > 0 && !visited[k]) {
                double dist = min_dist[min_index] + graph[min_index * n + k];
                if (dist < min_dist[k]) {
                    min_dist[k] = dist;
                    parent[k] = min_index;
                }
            }
        }

        __syncthreads();
    }
}
