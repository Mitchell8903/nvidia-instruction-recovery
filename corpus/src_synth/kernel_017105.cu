// task: Construct Octree nodes from AABB centroids (float3, level-by-level, int node_indices)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   centroids: float3 array of AABB centroids
// bounds: centroids is at least 1 element long
// launch: grid stride loop with dynamic shared memory allocation for node storage

__device__ __forceinline__ void store_node(float3& centroid, int level, int index) {
    extern __shared__ float s_nodes[];
    int node_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (node_id < 1024) { // Assuming max 1024 nodes per block for simplicity
        s_nodes[node_id * 3] = centroid.x; // WAW race here: multiple threads write to the same address without coordination
        s_nodes[node_id * 3 + 1] = centroid.y;
        s_nodes[node_id * 3 + 2] = centroid.z;
        s_nodes[node_id * 3 + 6] = level;
        s_nodes[node_id * 3 + 7] = index;
    }
    __syncthreads();
}

extern "C" __global__ void kernel_entry(const float* centroids, int num_centroids, int* node_indices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_centroids) return;

    float3 centroid;
    centroid.x = centroids[idx * 3];
    centroid.y = centroids[idx * 3 + 1];
    centroid.z = centroids[idx * 3 + 2];

    int level = blockIdx.y; // Assuming each block processes one level of the octree
    int index = node_indices[idx];

    store_node(centroid, level, index);
}
