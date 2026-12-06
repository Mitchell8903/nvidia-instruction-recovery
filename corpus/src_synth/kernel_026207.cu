// task: Calculate log-posterior for parameters of a Bayesian deep learning model (float, Variational Dropout)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input data matrix (float*), n_samples - number of samples (int), n_features - number of features (int), params - parameter vector (float*), n_params - number of parameters (int)
// bounds: n_samples > 0, n_features > 0, n_params > 0
// launch: grid-stride loop over all samples and parameters

extern "C" __global__ void kernel_entry(float* data, int n_samples, int n_features, float* params, int n_params) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples * n_params) return;

    long long sample_idx = idx / n_params;
    long long param_idx = idx % n_params;

    // Bounds check
    if (sample_idx >= n_samples || param_idx >= n_params) return;

    float data_val = data[sample_idx * n_features + param_idx];
    float param_val = params[param_idx];

    // Example operation: log-posterior calculation
    float log_posterior = data_val * param_val;

    // Swap the order of read and write that introduce a race condition
    data[idx] = log_posterior; // Write result back to memory (if needed)
}
