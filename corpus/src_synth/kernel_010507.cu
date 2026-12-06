// task: FDM setup of initial conditions for a Digital Option using FDM (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   strike_price: float - Strike price of the Digital Option
// bounds: strike_price > 0.0f
// launch: grid size is (1, 1, 1) with block size (N, 1, 1)
extern "C" __global__ void kernel_entry(float* payoff, const float* prices, const int N, const float strike_price) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float price = prices[idx];
    if (price > strike_price) {
        payoff[idx] = 1.0f; // Option is in-the-money
    } else {
        payoff[idx] = 0.0f; // Option is out-of-the-money
    }
}
