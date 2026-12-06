// task: Simulate impact of currency fluctuations (double, exchange rate application, element-wise).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input array (double), n - number of elements, rates - exchange rate array (double), r - rate count
// bounds: 0 <= n <= 1024 * 1024, 0 <= r <= 1024
// launch: at least 1 block with at least 1 thread

__device__ double apply_rate(double value, double rate) {
    return value * rate;
}

extern "C" __global__ void kernel_entry(double* x, long long n, const double* rates, long long r) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n && i % r == 0) {
        double rate = rates[i / r];
        // Remove __syncthreads() to introduce WAR race
        x[i] = apply_rate(x[i], rate);
    }
}
