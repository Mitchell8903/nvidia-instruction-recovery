// task: Calculate call option payoff (float) considering transaction costs as a deduction.
// injection_type: safe

#include <cuda_runtime.h>

// args:   strike_price (float), spot_price (float), transaction_cost (float)
// bounds: strike_price, spot_price, transaction_cost are non-negative
// launch: grid-stride loop; no bounds checking on kernel arguments

extern "C" __global__ void kernel_entry(float* output, const float* strike_price, const float* spot_price, const float* transaction_cost) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float strike = strike_price[idx];
    float spot = spot_price[idx];
    float cost = transaction_cost[idx];

    float payoff = max(0.0f, spot - strike);
    output[idx] = payoff - cost;
}
