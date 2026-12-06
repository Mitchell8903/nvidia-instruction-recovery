// task: Compute Vega using finite differences (double, perturb volatility, MC pricing)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   S0 - initial stock price (double)
// bounds: N/A
// launch: grid-stride loop over time steps

extern "C" __global__ void kernel_entry(double* S0, double dt, int n_steps) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n_steps) { // Change from < to <=
        double perturbation = 1e-7; // Perturbation for finite difference
        double S0_perturbed = S0[idx] * (1.0 + perturbation);
        
        // Forward finite difference
        double forward_diff = (S0_perturbed - S0[idx]) / perturbation;
        
        // Vega is the sensitivity to volatility, but since we don't have a
        // volatility parameter directly in the input, we simulate the change
        // in option price with respect to a hypothetical small change in sigma.
        // For simplicity, assume a Black-Scholes model and use the implied
        // volatility from the S0 value. This is a conceptual representation.
        
        // Simulated Vega using forward difference
        double vega = forward_diff; // This is a placeholder for actual Vega calculation
        
        // Store or further process the vega value as needed
    }
}
