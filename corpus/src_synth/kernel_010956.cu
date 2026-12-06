// task: Simulate bond prices under multiple yield curve scenarios (double, vector of bonds)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* bond_prices, double* yields, int num_bonds, int num_scenarios) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bonds * num_scenarios) return;

    const int bond_id = idx / num_scenarios;
    const int scenario_id = idx % num_scenarios;
    const double yield = yields[scenario_id]; // OOB READ here, shift index by +1

    // Simulate bond price using the given yield
    // Example formula: bond_price = 100 * exp(-yield * time_to_maturity)
    // Assume fixed time_to_maturity for simplicity
    const double time_to_maturity = 5.0; // years
    double bond_price = 100.0 * exp(-yield * time_to_maturity);

    bond_prices[idx] = bond_price;
}
