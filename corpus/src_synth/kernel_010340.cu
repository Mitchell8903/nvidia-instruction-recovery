// task: MC simulation for a batch of barrier options with different barrier levels (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   price - stock price at time t (float)
//         barrier - barrier level for the option (float)
//         payoff - payoff value if barrier is not crossed (float)
// bounds: gridDim.x == batch size, blockDim.x == 1
// launch: call with one block per batch item, no shared memory

__device__ float calculatePayoff(float price, float barrier, float payoff) {
    return price < barrier ? payoff : 0.0f;
}

extern "C" __global__ void kernel_entry(float *prices, float *barriers, float *payoffs, int batchSize) {
    long long idx = blockIdx.x; // Each block handles one item
    if (idx >= batchSize) return;

    payoffs[idx] = calculatePayoff(prices[idx], barriers[idx + 1], 10.0f); // OOB read vulnerability here
}
