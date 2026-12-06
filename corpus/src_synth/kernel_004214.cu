// task: Graph Coloring: conflict detection (bool conflict)
// injection_type: oob_write

#include <cuda_runtime.h>

#define MAX_VERTICES 1024

__device__ bool check_conflict(int* colors, int v, int color) {
    for (int i = 0; i <= v; ++i) { // Change "<" to "<=" to remove bounds guard
        if (colors[i] == color && i != v) {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* colors, bool* conflicts, int n) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) {
        bool conflict = check_conflict(colors, v, colors[v]);
        conflicts[v] = conflict; // No change here
    }
}
