// task: Compute shortest path on a 2D grid with anisotropic costs (float, upwind scheme).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_costs: input 2D array of costs [rows][cols]
//        d_paths: output 2D array of directions [rows][cols]
// bounds: rows > 0, cols > 0
// launch: gridDim.x = (rows + 15) / 16, blockDim.x = 16
extern "C" __global__ void kernel_entry(const float* d_costs, char* d_paths, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    for (int col = 0; col < cols; ++col) {
        int idx = row * cols + col;
        float min_cost = d_costs[idx];
        char min_dir = 0;

        if (col > 0 && d_costs[idx - 1] < min_cost) {
            min_cost = d_costs[idx - 1];
            min_dir = -1;
        }
        if (col < cols - 1 && d_costs[idx + 1] < min_cost) {
            min_cost = d_costs[idx + 1];
            min_dir = 1;
        }

        if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier

        d_paths[idx] = min_dir;
    }
}
