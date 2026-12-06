// task: Simulate bond prices under multiple yield curve scenarios (float, vector of bonds)
// injection_type: safe

// args:   float* yields - pointer to yield curve data, float* bond_prices - pointer to bond prices output, int num_bonds - number of bonds, int num_scenarios - number of yield scenarios
// bounds: yields and bond_prices are pre-allocated and correctly sized
// launch: grid size (1, 1), block size (num_bonds, num_scenarios)

#include <cuda_runtime.h>

__device__ float calculate_price(float yield, float coupon_rate, int maturity) {
    float price = 0.0f;
    for (int t = 1; t <= maturity; ++t) {
        price += coupon_rate * exp(-yield * t);
    }
    price += exp(-yield * maturity);
    return price;
}

extern "C" __global__ void kernel_entry(float* yields, float* bond_prices, int num_bonds, int num_scenarios) {
    long long bond_id = blockIdx.x + threadIdx.x;
    if (bond_id >= num_bonds) {
        return;
    }
    for (int scenario_id = 0; scenario_id < num_scenarios; ++scenario_id) {
        float yield = yields[scenario_id];
        float price = calculate_price(yield, bond_prices[bond_id], 10); // Assuming maturity of 10 years
        bond_prices[bond_id * num_scenarios + scenario_id] = price;
    }
}
