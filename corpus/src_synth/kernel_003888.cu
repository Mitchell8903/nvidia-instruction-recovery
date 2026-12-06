// task: Prim's MST on `float` weighted adjacency list using `atomicCAS` (float weights)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_adj, float* d_dist, char* d_visited, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    __shared__ float s_min_dist[256];
    s_min_dist[tid] = -1.0f; // Initialize with a sentinel value

    int min_id = -1;
    for (int i = 0; i < n; ++i) {
        if (d_visited[i]) continue;

        float dist = d_adj[n * tid + i];
        if (dist >= 0.0f && (min_id == -1 || dist < s_min_dist[tid])) {
            min_id = i;
            s_min_dist[tid] = dist; // Moved write after read
        }
    }

    __syncthreads();
    if (tid == 0) {
        int global_min_id = -1;
        float global_min_dist = -1.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            if (s_min_dist[i] >= 0.0f && (global_min_id == -1 || s_min_dist[i] < global_min_dist)) {
                global_min_id = tid * blockDim.x + i;
                global_min_dist = s_min_dist[i];
            }
        }

        if (global_min_id != -1) {
            d_visited[global_min_id / n] = 1;
            d_dist[global_min_id / n] = global_min_dist;
        }
    }
}
