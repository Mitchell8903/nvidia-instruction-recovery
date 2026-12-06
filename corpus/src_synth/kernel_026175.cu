// task: Compute log-prior for latent space variables (double, Normal)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input data, n - number of elements
// bounds: n > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(double *x, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Compute log-prior for a single element
        double value = x[idx];
        double mean = 0.0; // Mean of the Normal distribution
        double stddev = 1.0; // Standard deviation of the Normal distribution

        // Log-prior formula: -0.5 * (log(2 * pi) + 2 * log(stddev) + ((value - mean) / stddev)^2)
        double log_prior = -0.5 * (log(2.0 * M_PI) + 2.0 * log(stddev) + pow((value - mean) / stddev, 2));

        // Store the result back to global memory
        x[idx] = log_prior; // Removed atomicAdd for WAW data race injection
    }
}
