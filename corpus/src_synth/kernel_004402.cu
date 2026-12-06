// task: Graph querying: calculating graph diameter (int diameter)
// injection_type: safe

#include <cuda_runtime.h>

#define MAX_NODES 1024

__device__ int calculate_diameter(int* distances, int n) {
    int max_distance = -1;
    for (int i = 0; i < n; ++i) {
        if (distances[i] > max_distance) {
            max_distance = distances[i];
        }
    }
    return max_distance;
}

extern "C" __global__ void kernel_entry(int* graph, int* distances, int n) {
    extern __shared__ int shared_distances[];

    int node_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (node_id >= n) return;

    for (int i = 0; i < n; ++i) {
        if (graph[node_id * n + i] != -1) {
            shared_distances[threadIdx.x * n + i] = distances[i] + graph[node_id * n + i];
        } else {
            shared_distances[threadIdx.x * n + i] = INT_MAX;
        }
    }

    __syncthreads();

    for (int k = 0; k < blockDim.x; ++k) {
        if (threadIdx.x != k) {
            for (int j = 0; j < n; ++j) {
                shared_distances[threadIdx.x * n + j] = min(
                    shared_distances[threadIdx.x * n + j],
                    shared_distances[k * n + j] + shared_distances[threadIdx.x * n + k]
                );
            }
        }
    }

    __syncthreads();

    distances[node_id] = calculate_diameter(shared_distances, n);
}
