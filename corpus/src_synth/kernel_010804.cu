// task: Monte Carlo ES calculation (float, historical simulation, daily returns)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_returns: input float array of daily returns
//         d_path_returns: output float array to store path returns
// bounds: 0 <= i < num_paths * num_steps
// launch: <<<grid_size, block_size>>>, where grid_size and block_size are powers of 2
extern "C" __global__ void kernel_entry(const float* d_returns, float* d_path_returns, int num_paths, int num_steps) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_paths * num_steps)) return;

    const int path_idx = static_cast<int>(idx / num_steps);
    const int step_idx = static_cast<int>(idx % num_steps);

    float path_return = 1.0f;
    for (int i = 0; i <= step_idx; ++i) {
        path_return *= 1.0f + d_returns[path_idx * num_steps + i];
    }
    d_path_returns[idx] = path_return - 1.0f; // Removed atomicAdd, if check
}
