// task: Execute a simple branching logic (if-else) based on a threshold value on simulated prices (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* prices, double threshold, char* results, int numPrices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPrices) return;

    double price = prices[idx];
    if (price > threshold) {
        results[idx] = 1;
    } else {
        results[idx] = 0;
    }

    __syncthreads(); // Introduce barrier divergence
}
