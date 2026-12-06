// task: Update triangle adjacency list after deleting triangles (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void update_adjacency_list(float* triangles, char* adj_list, int* indices, int n_triangles) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_triangles) return;

    float* tri = triangles + tid * 9; // Each triangle has 3 vertices and each vertex is a 3D vector
    char* adj = adj_list + tid * 6;   // Each triangle has 6 adjacency flags

    for (int i = 0; i < 3; ++i) {
        int idx = indices[i];
        if (idx >= n_triangles) continue;

        float* other_tri = triangles + idx * 9;
        char* other_adj = adj_list + idx * 6;

        for (int j = 0; j < 3; ++j) {
            if (tri[j] == other_tri[i]) {
                if (threadIdx.x % 2 == 0) __syncthreads();
                other_adj[i * 2] = adj[i * 2];
                other_adj[i * 2 + 1] = adj[i * 2 + 1];
                if (threadIdx.x % 2 != 0) __syncthreads();
            }
        }
    }
}

extern "C" __global__ void kernel_entry(float* triangles, char* adj_list, int* indices, int n_triangles) {
    update_adjacency_list(triangles, adj_list, indices, n_triangles);
}
