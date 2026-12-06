// task: Calculate rainbow call option payoff (float) on two assets, max of assets.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   strike_price (float), asset1_price (float), asset2_price (float)
// bounds: strike_price > 0, asset1_price >= 0, asset2_price >= 0
// launch: grid-stride loop, no bounds assumptions
extern "C" __global__ void kernel_entry(float* payoffs, float strike_price, float asset1_price, float asset2_price) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float max_asset_price;

    if (threadIdx.x == 0) {
        max_asset_price = fmaxf(asset1_price, asset2_price);
    }
    // Removed the __syncthreads()

    if (idx < gridDim.x * blockDim.x) {
        payoffs[idx] = fmaxf(max_asset_price - strike_price, 0.0f); // Race condition here
    }
}
