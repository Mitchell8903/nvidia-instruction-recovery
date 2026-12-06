// task: Calculate European Put option payoff (double, K-S)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   S - underlying price (double)
//         X - strike price (double)
//         t - time to maturity (double)
// bounds: S, X > 0; 0 <= t <= 1
// launch: grid stride loop over S and X with fixed block size

__device__ double european_put(double S, double X) {
    if (S < X) return X - S;
    return 0.0;
}

extern "C" __global__ void kernel_entry(const double* Ss, const double* Xs, const double t, double* results, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    double S = Ss[idx];
    double X = Xs[idx];

    // Inject WAW data race by removing the atomic protection
    results[idx] = european_put(S, X);  // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
}
