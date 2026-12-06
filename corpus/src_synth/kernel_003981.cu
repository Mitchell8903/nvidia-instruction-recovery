// task: BFS for counting nodes reachable from multiple sources (int reachable_count)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_grid - input grid data, s_sources - source nodes, n_sources - number of sources, reachable_count - output count of reachable nodes
// bounds: grid dimensions are positive, s_sources contains valid node indices within grid dimensions
// launch: grid size must be at least as large as the number of nodes to ensure all nodes are processed

extern "C" __global__ void kernel_entry(int* d_grid, int* s_sources, int n_sources) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_sources) return;

    const int source = s_sources[tid];
    const int grid_size = gridDim.x * blockDim.x;
    __shared__ int shared_grid[256];

    // Initialize shared memory
    for (int i = threadIdx.x; i < 256; ++i) {
        shared_grid[i] = d_grid[source + i];
    }

    int count = 0;
    for (long long i = source + 256 * blockIdx.x; i < grid_size; i += grid_size) {
        if (i >= grid_size || shared_grid[threadIdx.x % 256] == -1) break;
        shared_grid[i % 256] = -1;
        count++;
    }

    // Atomic add to global count
    atomicAdd((int*)&d_grid[grid_size], count);
}
