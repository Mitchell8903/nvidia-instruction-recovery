// task: Simulate multi-asset GBM paths (double, Euler, Cholesky) for N assets, store final prices.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *prices, const double *drifts, const double *diffusions, const double *correlations, const int *N, const int *steps, const double *dt) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= *N) return;

    int idx = i * (*steps);
    for (int t = 1; t < *steps; ++t) {
        double sum = 0.0;
        for (int j = 0; j < *N; ++j) {
            sum += correlations[i * *N + j] * diffusions[j];
        }
        // Introduce race by removing __syncthreads()
        prices[idx + t] = prices[idx] * exp((drifts[i] - 0.5 * diffusions[i] * diffusions[i]) * dt[t] + sum);
    }
}
