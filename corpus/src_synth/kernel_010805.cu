// task: Monte Carlo ES calculation (double, historical simulation, daily returns)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - double* to daily returns array
// bounds: grid size must be at least 1, block size must be at least 1
// launch: one block per day, threads per block = 1

extern "C" __global__ void kernel_entry(double* data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x) {
        // Monte Carlo ES calculation here
        // Example: Calculate the expected shortfall for a given confidence level
        double es = 0.0;
        for (int i = 0; i < 10000; ++i) { // Monte Carlo simulations
            double path_sum = 0.0;
            for (int j = 0; j <= idx; ++j) {
                path_sum += data[j];
            }
            if (path_sum < 0) {
                es += path_sum;
            }
        }
        __syncthreads(); // Missing sync here
        es /= 10000.0;
        // Store result or perform further operations
    }
}
