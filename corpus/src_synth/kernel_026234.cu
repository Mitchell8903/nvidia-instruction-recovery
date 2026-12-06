// task: Evaluate log-likelihood for a Bayesian robust principal component analysis (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input data array [n_samples * n_features]
// bounds: n_samples > 0, n_features > 0
// launch: grid-stride loop over all samples and features

__device__ double compute_distance(double* x1, double* x2, int n_features) {
    double dist = 0.0;
    for (int i = 0; i < n_features; ++i) {
        double diff = x1[i] - x2[i];
        dist += diff * diff;
    }
    return sqrt(dist);
}

extern "C" __global__ void kernel_entry(double* x, int n_samples, int n_features, double* log_likelihoods) {
    const int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx < n_samples) {
        for (int feature_idx = 0; feature_idx < n_features; ++feature_idx) {
            double distance = compute_distance(&x[sample_idx * n_features], &x[feature_idx * n_features], n_features);
            // WAW race: Replace atomicAdd with a plain non-atomic write
            log_likelihoods[sample_idx] += -log(distance);  // Race here
        }
    }
}
