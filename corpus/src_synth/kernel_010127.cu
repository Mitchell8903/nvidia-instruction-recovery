// task: Calculate maximum drawdown (double) for each simulated portfolio path.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_paths - array of portfolio paths (double*), n_steps - number of steps in a path (int), n_paths - total number of paths (int)
// bounds: n_steps >= 1, n_paths > 0
// launch: grid size = ceil(n_paths / blockDim.x), block size = blockDim.x

__device__ double max_drawdown(double* path, int n_steps) {
    double min_val = path[0];
    double max_draw = 0.0;
    for (int i = 1; i < n_steps; ++i) {
        if (path[i] < min_val) {
            min_val = path[i];
        }
        double drawdown = (path[i] - min_val) / path[i-1];
        if (drawdown > max_draw) {
            max_draw = drawdown;
        }
    }
    return max_draw;
}

extern "C" __global__ void kernel_entry(double* d_paths, double* d_max_drawdowns, int n_steps, int n_paths) {
    int path_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (path_id < n_paths) {
        d_max_drawdowns[path_id] = max_drawdown(&d_paths[path_id * n_steps], n_steps);
    }
}
