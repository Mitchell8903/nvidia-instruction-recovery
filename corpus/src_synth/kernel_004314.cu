// task: Graph indexing: path index construction (int path_index)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   path_data: input data for paths, grid_size: size of the grid, stride: stride between elements in path_data
// bounds: path_data is at least grid_size * (grid_size - 1) elements long
// launch: grid_size x grid_size block configuration

extern "C" __global__ void kernel_entry(int* path_index, const int* path_data, int grid_size, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    for (int i = 0; i < grid_size - 1; ++i) {
        const long long global_idx = static_cast<long long>(idx) * stride + i;
        if (global_idx < 0 || global_idx >= grid_size * (grid_size - 1)) continue;
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        path_index[idx] += path_data[global_idx];
    }
}
