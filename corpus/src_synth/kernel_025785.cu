// task: Price Barrier option using Monte Carlo (double, path-dependent).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   double* h_prices - prices array, double* h_barrier - barrier array, double* h_option_values - option values array, int num_paths - number of paths, int num_steps - number of steps
// bounds: num_paths > 0, num_steps > 0
// launch: grid_size * block_size >= num_paths

extern "C" __global__ void kernel_entry(double* h_prices, double* h_barrier, double* h_option_values, int num_paths, int num_steps) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_paths) {
        double barrier = h_barrier[tid];
        bool breached = false;
        for (int step = 0; step <= num_steps; ++step) {
            if (h_prices[tid * (num_steps + 1) + step] > barrier) {
                breached = true;
                break;
            }
        }
        // Remove the sync to introduce a race
        h_option_values[tid] = breached ? 0.0 : 1.0;
    }
}
