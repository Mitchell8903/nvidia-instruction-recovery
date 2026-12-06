// task: Compute the empirical CDF (double) of simulated portfolio P&L.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *pnl, double *cdf, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double cumulative_sum = 0.0;
    for (int i = 0; i <= idx; ++i) {
        cumulative_sum += pnl[i];
    }

    // Inject WAW data race
    cdf[0] = cumulative_sum / idx; // Remove if (threadIdx.x == 0) guard
}
