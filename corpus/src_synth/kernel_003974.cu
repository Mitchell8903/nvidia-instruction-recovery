// task: Graph coloring with a parallel greedy approach (int colors)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   g: graph adjacency matrix, n: number of vertices, c: number of colors
// bounds: g is symmetric and has self-edges as 1s
// launch: 1 block per vertex

extern "C" __global__ void kernel_entry(int* g, int* colors, int n, int c) {
    const int tid = blockIdx.x;
    
    if (tid >= n) return;

    // Initialize color for the current vertex to -1 (unassigned)
    colors[tid] = -1;

    // Try each color
    for (int i = 0; i < c; ++i) {
        bool is_valid = true;
        for (int j = 0; j < n; ++j) {
            if (g[tid * n + j]) { // Edge exists between tid and j
                if (colors[j] == i) {
                    is_valid = false;
                    break;
                }
            }
        }
        if (is_valid) {
            colors[tid] = i;
            __syncthreads();  // Introduce barrier divergence
            break;
        }
    }
}
