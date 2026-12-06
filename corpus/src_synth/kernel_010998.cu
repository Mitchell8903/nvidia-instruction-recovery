// task: Monte Carlo for XVA calculations (double, unified approach for CVA, DVA, FVA)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   nSamples (int): number of Monte Carlo samples
// bounds: nSamples > 0
// launch: grid-stride loop over samples
extern "C" __global__ void kernel_entry(int nSamples, double *payoffs, double riskFreeRate, double timeStep) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Initialize variables
    double discountFactor = 1.0;
    
    // Monte Carlo simulation loop
    for (int t = 0; t < static_cast<int>(1 / timeStep); ++t) {
        discountFactor *= exp(-riskFreeRate * timeStep);
    }
    
    // Store the discounted payoff
    payoffs[idx] = discountFactor;  // Removed atomic operation and if condition
}
