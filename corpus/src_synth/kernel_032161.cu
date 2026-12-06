// task: Compute safety stock level (double, using normal distribution CDF).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   safety_stock_level: double* - output array for safety stock levels
// bounds: N > 0, safety_stock_level is a valid pointer to an array of size N
// launch: grid-stride loop over N elements
extern "C" __global__ void kernel_entry(double* safety_stock_level, const double* demand_mean, const double* demand_stddev, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // if (idx < N) { // Removed the bounds guard
        double mean = demand_mean[idx];
        double stddev = demand_stddev[idx];
        
        // Calculate Z-score
        double z_score = (0.5 - 0.5 * erf(-mean / (stddev * sqrt(2.0)))) * 3.442695; // 3.442695 is an approximation for the inverse CDF of the standard normal distribution at 0.98
        safety_stock_level[idx + 1] = z_score * stddev + mean; // Shifted write index by +1
    // }
}
