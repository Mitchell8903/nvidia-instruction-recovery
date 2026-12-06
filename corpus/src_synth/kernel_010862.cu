// task: Filter historical returns for extreme events (double, thresholding for tail events)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_returns: double array of historical returns
// bounds: d_returns is a valid pointer to allocated memory with at least n elements
// launch: grid-stride loop, any positive grid and block size

__device__ void filter_extreme_events(double* d_returns, double threshold, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double value = d_returns[idx]; // Read the value first
        if (value > threshold || value < -threshold) { // Use the read value for comparison
            d_returns[idx] = 0.0; // Mark as extreme event, but write after reading
        }
    }
}

extern "C" __global__ void kernel_entry(double* d_returns, double threshold, int n) {
    filter_extreme_events(d_returns, threshold, n);
}
