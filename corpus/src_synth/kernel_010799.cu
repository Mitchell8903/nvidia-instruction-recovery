// task: Monte Carlo CVA calculation (double, single counterparty, GBM, atomic update)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   nPaths (int): number of simulation paths
// bounds: nPaths > 0
// launch: 1 block with nPaths threads

extern "C" __global__ void kernel_entry(int nPaths, double *prices, double dt, double sigma, double mu) {
    int tid = threadIdx.x;
    if (tid >= nPaths) return;

    double price = prices[tid];
    for (int i = 0; i < 100; ++i) { // Simulate 100 time steps
        double z = __sinf(tid); // Simple pseudo-random number generator
        double drift = mu * dt;
        double diffusion = sigma * sqrt(dt) * z;
        price *= exp(drift + diffusion);
    }
    prices[tid] = price; // Remove the if (tid == 0) guard to introduce WAW race
}
