// task: BFS for int nodes with restricted maximum level (int max_lvl)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ bool is_within_bounds(int x, int y, int max_x, int max_y) {
    return (x >= 0 && x < max_x) && (y >= 0 && y < max_y);
}

extern "C" __global__ void kernel_entry(int* nodes, int* levels, int max_lvl, int grid_width, int grid_height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_width * grid_height) return;

    int x = idx % grid_width;
    int y = idx / grid_width;

    // Initialize level to -1 (unvisited)
    levels[idx] = -1;

    // Check if the node is within bounds
    if (!is_within_bounds(x, y, grid_width, grid_height)) return;

    // Breadth-first search logic
    __shared__ int shared_nodes[256];
    int shared_index = threadIdx.x;
    shared_nodes[shared_index] = nodes[idx];

    // Remove the synchronization barrier here to introduce WAR race
    // for (int lvl = 0; lvl <= max_lvl && shared_index < blockDim.x; ++lvl) {
    for (int lvl = 0; lvl <= max_lvl && shared_index < blockDim.x; ++lvl) {
        if (levels[shared_nodes[shared_index]] == -1) {
            levels[shared_nodes[shared_index]] = lvl;
            int node_x = shared_nodes[shared_index] % grid_width;
            int node_y = shared_nodes[shared_index] / grid_width;

            // Explore neighbors
            int dx[] = {0, 0, -1, 1};
            int dy[] = {-1, 1, 0, 0};

            for (int d = 0; d < 4; ++d) {
                int nx = node_x + dx[d];
                int ny = node_y + dy[d];

                if (is_within_bounds(nx, ny, grid_width, grid_height)) {
                    long long neighbor_idx = ny * grid_width + nx;
                    // __syncthreads(); // Removed synchronization barrier
                    if (levels[neighbor_idx] == -1) {
                        shared_nodes[shared_index] = neighbor_idx;
                        ++shared_index;
                    }
                }
            }
        }
    }
}
