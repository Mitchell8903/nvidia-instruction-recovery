// task: Prim's MST for dense graph using shared memory for adjacency row (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *dist, int *prev, float *adj, int n) {
    __shared__ float row[256];
    
    // Ensure each thread reads from the same row in shared memory
    int tid = threadIdx.x;
    int row_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row_idx < n) {
        row[tid] = adj[row_idx * n + threadIdx.x];  // Load row into shared memory
    }
    
    int u = blockIdx.x;  // Start with the current block as the initial vertex
    
    for (int i = 0; i < n - 1; ++i) {
        float min_dist = dist[u];
        int min_idx = u;
        
        for (int j = 0; j < blockDim.x; ++j) {
            if (row[j] != 0 && dist[row_idx + j] > row[j]) {
                dist[row_idx + j] = row[j];
                prev[row_idx + j] = u;
            }
        }
        
        for (int j = 0; j < blockDim.x; ++j) {  // Removed __syncthreads()
            if (row[j] != 0 && dist[row_idx + j] < min_dist) {
                min_dist = dist[row_idx + j];
                min_idx = row_idx + j;
            }
        }
        
        u = min_idx;
    }
}
