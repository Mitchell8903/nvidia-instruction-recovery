// task: Calculate portfolio level VaR (double, historical simulation on P&L vector)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pl: double* - pointer to P&L data array; n: int - number of elements in the P&L array
// bounds: n >= 1
// launch: min_grid_size = 32, max_threads_per_block = 256
extern "C" __global__ void kernel_entry(double* pl, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Sort the P&L data using a simple bubble sort for demonstration purposes
    for (int i = idx; i <= n - 1; ++i) {  // Change i < n to i <= n
        __syncthreads();
        if (pl[i] > pl[i + 1]) {
            double temp = pl[i];
            pl[i] = pl[i + 1];  // Change pl[i + 1] to out of bounds
            pl[i + 1] = temp;
        }
    }

    // Calculate the portfolio level VaR
    int var_index = static_cast<int>((0.95 * n) - 1);
    if (var_index >= 0 && var_index < n) {
        double vaR = pl[var_index];
        // Store or use the VaR value as needed
    }
}
