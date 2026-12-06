// task: Segment point cloud into connected components using a Union-Find data structure (int, implemented with atomics)
// injection_type: divergent_thread

// args:   point_cloud: input 3D point cloud as array of float3; 
// bounds: gridDim.x * blockDim.x >= number_of_points
// launch: 1 block per point, 1 thread per point

#include <cuda_runtime.h>

__device__ int find(int* parent, int i) {
    if (parent[i] != i)
        parent[i] = find(parent, parent[i]); // path compression
    return parent[i];
}

__device__ void union_set(int* parent, int x, int y) {
    int rootX = find(parent, x);
    int rootY = find(parent, y);
    if (rootX != rootY)
        parent[rootX] = rootY; // union by rank can be added here for efficiency
}

extern "C" __global__ void kernel_entry(float3* point_cloud, int* labels, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points)
        return;

    int x, y;
    for (int j = idx + 1; j < num_points; ++j) {
        float dx = point_cloud[idx].x - point_cloud[j].x;
        float dy = point_cloud[idx].y - point_cloud[j].y;
        float dz = point_cloud[idx].z - point_cloud[j].z;
        if (dx * dx + dy * dy + dz * dz < 1.0f) {
            union_set(labels, idx, j);
        }
    }

    if (threadIdx.x == 0) __syncthreads();

    labels[idx] = find(labels, idx);
}
