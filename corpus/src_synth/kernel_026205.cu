// task: Compute log-prior for cutpoints in ordinal regression (double, ordered Normal)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double normal_cdf(double x) {
    return 0.5 * (1.0 + erf(x / sqrt(2.0)));
}

extern "C" __global__ void kernel_entry(
    const double* cutpoints,
    const double* weights,
    int num_cutpoints,
    int* output
) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(num_cutpoints)) return;

    double log_prior = 0.0;
    for (int i = 0; i < num_cutpoints - 1; ++i) {
        double delta = cutpoints[i + 1] - cutpoints[i];
        double z1 = (cutpoints[i] - 0.5 * delta) / sqrt(2.0);
        double z2 = (cutpoints[i + 1] + 0.5 * delta) / sqrt(2.0);
        log_prior += weights[i] * (normal_cdf(z2) - normal_cdf(z1));
    }

    // Removed __syncthreads() here
    output[index] = static_cast<int>(log_prior);
}
