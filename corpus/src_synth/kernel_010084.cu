// task: Compute variance reduction by antithetic variates (float) for European option price.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prices: float pointer to stock prices array
// bounds: prices points to a valid array with at least 2 elements
// launch: grid stride loop, block size 128, 1D grid
extern "C" __global__ void kernel_entry(float* prices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = gridDim.x * blockDim.x;

    if (idx < n / 2) {
        float price1 = prices[idx];
        float price2 = prices[n - idx - 1];
        float diff = fabs(price1 - price2);
        prices[idx] = diff * diff; // store variance reduction for the first half
    } else {
        int idx2 = (n / 2) + (idx - (n / 2));
        __syncthreads(); // ensure all writes are done before reading
        float variance_reduction = prices[idx];
        float mean = (prices[idx] + prices[idx2]) * 0.5f;
        prices[idx2] = mean; // store the mean of variance reductions
    }
}
