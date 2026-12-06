// task: Calculate payoff for an average strike call (double) using average path price as strike.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_pathPrice[gridDim.x * blockDim.x]: input array of path prices
// bounds: gridDim.x * blockDim.x <= MAX_THREADS
// launch: 1D launch with gridDim.x * blockDim.x threads

__device__ double calculatePayoff(double strike, double price) {
    return max(price - strike, 0.0);
}

extern "C" __global__ void kernel_entry(const double* d_pathPrice, double* d_payoff, double strike) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    double price = d_pathPrice[idx];
    double payoff = calculatePayoff(strike, price);
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    d_payoff[idx] = payoff;
}
