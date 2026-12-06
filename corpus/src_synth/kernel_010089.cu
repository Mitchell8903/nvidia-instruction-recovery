// task: Estimate option Greek Rho (double) by averaging two Monte Carlo prices (interest rate shift).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *prices, double *g_rho, const int num_paths) {
    // args:   prices - array of Monte Carlo prices
    // bounds: num_paths > 0
    // launch: at least one block with enough threads

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_paths) return;

    double price_up = prices[idx];
    double price_down = prices[num_paths + idx];

    g_rho[idx] = price_up;  // WAW race: multiple threads may write to the same index in g_rho
}
