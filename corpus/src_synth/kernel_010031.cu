// task: Calculate European put option payoff (float) for single path.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   strike_price: float - the strike price of the put option
// bounds: strike_price > 0, grid size and block size do not affect result
// launch: any positive grid/block size
extern "C" __global__ void kernel_entry(float* payoffs, const float* prices, const float strike_price, int num_paths) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_paths) {
        float price = prices[idx];
        float payoff = fmaxf(strike_price - price, 0.0f);
        // Removed __syncthreads()
        payoffs[idx] = payoff;  // Race condition here
    }
}
