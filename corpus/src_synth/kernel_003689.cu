// task: Graph reachability matrix computation (bool reachability)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define ROWS 1024
#define COLS 1024

__device__ bool is_reachable(int* graph, int row, int col) {
    return row >= 0 && row < ROWS && col >= 0 && col < COLS && graph[row * COLS + col];
}

extern "C" __global__ void kernel_entry(bool* reachability, int* graph, int nodes) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < nodes && col < nodes) {
        bool reachable = is_reachable(graph, row, col);
        // Inject WAW data race by removing atomic protection
        reachability[row * nodes + col] = reachable; // Plain write instead of atomic operation
    }
}
