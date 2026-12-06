// task: Graph coloring using parallel DSatur algorithm (int colors)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define MAX_COLORS 32

// args:   int *graph - adjacency matrix of the graph
// bounds: n <= 1024, graph is symmetric and diagonally dominant with non-negative entries
// launch: grid size (n+7)/8, block size 512
extern "C" __global__ void kernel_entry(int *graph, int n, int *colors) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int color_count[MAX_COLORS] = {0};
    for (int j = 0; j < n; ++j) {
        if (graph[idx * n + j] != 0) {
            int col = colors[j];
            if (col >= 0 && col < MAX_COLORS) {
                color_count[col] += 1;  // Injected non-atomic write
            }
        }
    }

    int dsatur = 0;
    for (int c = 0; c < MAX_COLORS; ++c) {
        if (color_count[c] > dsatur) {
            dsatur = color_count[c];
        }
    }

    int min_color = -1;
    for (int c = 0; c < MAX_COLORS; ++c) {
        bool valid = true;
        for (int j = 0; j < n; ++j) {
            if (graph[idx * n + j] != 0 && colors[j] == c) {
                valid = false;
                break;
            }
        }
        if (valid) {
            min_color = c;
            break;
        }
    }

    colors[idx] = min_color;
}
