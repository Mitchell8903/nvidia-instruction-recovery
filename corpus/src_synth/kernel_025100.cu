// task: GMM-EM: Calculate BIC (Bayesian Information Criterion) score for GMM
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   log_likelihoods - float*, input: log-likelihoods for each data point in the GMM
//         n_data_points - int, input: number of data points
//         n_components - int, input: number of components in the GMM
// bounds: n_data_points > 0, n_components > 0
// launch: gridDim.x * blockDim.x >= n_data_points

extern "C" __global__ void kernel_entry(float* log_likelihoods, int n_data_points, int n_components) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n_data_points) {  // Out-of-bounds write due to i being one past the valid range
        float max_log_likelihood = -1e30f;
        for (int i = 0; i < n_components; ++i) {
            max_log_likelihood = fmaxf(max_log_likelihood, log_likelihoods[idx * n_components + i]);
        }
        
        // Avoid division by zero
        if (max_log_likelihood == -1e30f) {
            max_log_likelihood = 0.0f;
        } else {
            max_log_likelihood = exp(max_log_likelihood);
        }

        float bic = n_data_points * log(max_log_likelihood) - n_components * log(n_data_points / 2.0f);
        // Store the result back to global memory if needed, e.g., for reduction
    }
}
