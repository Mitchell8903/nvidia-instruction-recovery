// task: Hierarchical: Update cluster representatives (e.g., centroids) after a merge
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* old_representatives,
    float* new_representatives,
    int* cluster_assignments,
    int num_clusters,
    int num_points
) {
    long long point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (point_idx < num_points) {
        int cluster_id = cluster_assignments[point_idx];
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads(); // Barrier inside the divergent branch
        }
        atomicAdd(&new_representatives[cluster_id * 3], old_representatives[point_idx * 3]);
        atomicAdd(&new_representatives[cluster_id * 3 + 1], old_representatives[point_idx * 3 + 1]);
        atomicAdd(&new_representatives[cluster_id * 3 + 2], old_representatives[point_idx * 3 + 2]);
    }
}
