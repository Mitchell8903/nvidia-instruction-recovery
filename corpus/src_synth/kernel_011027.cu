// task: Simulate portfolio rebalancing with transaction costs (float, optimization per path)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   weights: array of current weights, size n
//         target_weights: array of target weights, size n
//         prices: array of asset prices, size n
//         transaction_costs: array of transaction costs per unit, size n
//         n: number of assets
// bounds: 0 <= i < n for all arrays
// launch: gridDim.x * blockDim.x = n

__device__ float calculate_cost(float current_weight, float target_weight, float price, float cost_per_unit) {
    return (target_weight - current_weight) * price * cost_per_unit;
}

extern "C" __global__ void kernel_entry(float* weights, float* target_weights, float* prices, float* transaction_costs, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) {
        return;
    }

    float current_weight = weights[i];
    float target_weight = target_weights[i];
    float price = prices[i];
    float cost_per_unit = transaction_costs[i];

    __syncthreads();

    weights[i] += calculate_cost(current_weight, target_weight, price, cost_per_unit);

    __syncthreads();
}
