// task: Perform scenario analysis: recalculate P&L (double) under new market conditions (parameters).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   price (char), quantity (int), cost_price (double), selling_price (double)
// bounds: price, quantity within valid trading range; cost_price <= selling_price
// launch: grid-stride loop over each stock

__device__ double calculate_pnl(char* prices, int* quantities, double cost_price, double selling_price) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= prices[0]) return 0.0;

    char price = prices[idx];
    int quantity = quantities[idx];

    double pnl = ((double)quantity * (selling_price - cost_price));
    return pnl;
}

extern "C" __global__ void kernel_entry(double* results, char* prices, int* quantities, double cost_price, double selling_price) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= prices[0]) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    double pnl = calculate_pnl(prices, quantities, cost_price, selling_price);
    results[idx] = pnl;
}
