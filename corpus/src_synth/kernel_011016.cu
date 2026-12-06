// task: Calculate portfolio volatility (double, historical weighted standard deviation)
// injection_type: waw_data_race

// args:   prices: pointer to double array of historical prices
// bounds: prices array is at least length gridDim.x * blockDim.x
// launch: 1D block

extern "C" __global__ void kernel_entry(double* prices, double* result) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= blockDim.x * gridDim.x) return;

    double sum = 0.0;
    double sum_sq = 0.0;

    // Calculate the mean and variance
    for (long long i = 0; i < blockDim.x * gridDim.x; ++i) {
        __syncthreads();
        if (i % blockDim.x == threadIdx.x) {
            sum += prices[i];
            sum_sq += prices[i] * prices[i];
        }
        __syncthreads();

        double mean = sum / (blockDim.x * gridDim.x);
        double variance = (sum_sq / (blockDim.x * gridDim.x)) - (mean * mean);

        // Write the result
        result[blockIdx.x] = sqrt(variance);  // Removed if (threadIdx.x == 0)
    }
}
