// task: Evaluate network connectivity between facilities (int, BFS from each source, atomic).
// injection_type: waw_data_race

#include <cuda_runtime.h>
#define MAX_FACILITIES 1024

__device__ void bfs_kernel(int* distances, int* visited, const int* adj_matrix, int num_facilities) {
    __shared__ bool shared_visited[MAX_FACILITIES];
    bool current_visited = false;
    
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_facilities; i += blockDim.x * gridDim.x) {
        if (!visited[i]) {
            distances[i] = 0;
            visited[i] = true;  // Vulnerable: Atomic write replaced with plain non-atomic write
        } else {
            distances[i] = -1;
        }
    }
    __syncthreads();

    for (int level = 0; level < num_facilities; ++level) {
        current_visited = false;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_facilities; i += blockDim.x * gridDim.x) {
            if (visited[i]) {
                for (int j = 0; j < num_facilities; ++j) {
                    if (adj_matrix[i * num_facilities + j] && distances[j] == -1) {
                        distances[j] = level + 1;
                        visited[j] = true;  // Vulnerable: Atomic write replaced with plain non-atomic write
                        current_visited = true;
                    }
                }
            }
        }
        __syncthreads();
        if (!current_visited) break;
    }
}

extern "C" __global__ void kernel_entry(int* distances, int* visited, const int* adj_matrix, int num_facilities) {
    bfs_kernel(distances, visited, adj_matrix, num_facilities);
}
