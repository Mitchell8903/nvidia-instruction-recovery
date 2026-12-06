// task: Evaluate objective function (double) for Heston calibration by summing squared errors of simulated vs market prices.
// injection_type: safe

#include <cuda_runtime.h>

// args:   double* h_prices - host array of market prices, float* d_sim_prices - device array of simulated prices, int n_points - number of data points
// bounds: n_points > 0
// launch: grid-stride loop with at least one block and one thread
extern "C" __global__ void kernel_entry(double* h_prices, float* d_sim_prices, int n_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    double diff = h_prices[idx] - d_sim_prices[idx];
    atomicAdd(&h_prices[0], diff * diff);
}
