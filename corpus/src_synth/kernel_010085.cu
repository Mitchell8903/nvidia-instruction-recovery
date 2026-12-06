// task: Compute variance reduction by control variates (double) for European option price.
// injection_type: raw_data_race

#include <cuda_runtime.h>
#include <math.h>

// args:   prices: [in] - array of Monte Carlo simulation prices
//         means:  [out] - array to store variance reduction means
// bounds: prices and means arrays have the same size
// launch: grid-stride loop, each thread computes mean for a single element

__device__ double safe_div(double numerator, double denominator) {
    return denominator == 0 ? 0 : numerator / denominator;
}

extern "C" __global__ void kernel_entry(double* prices, double* means, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        // Initialize mean to zero
        double mean = 0.0;

        // Grid-stride loop to compute the mean for the current index
        for (long long i = idx; i < size; i += gridDim.x * blockDim.x) {
            mean += prices[i];
        }

        mean = safe_div(mean, size);

        // Store the computed mean without synchronization
        means[idx] = mean;
    }
}
