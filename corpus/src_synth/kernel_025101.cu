// task: GMM-EM: Calculate AIC (Akaike Information Criterion) score for GMM
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   log_likelihoods - array of log-likelihood values for each data point
// bounds: log_likelihoods is a valid pointer to an array of floats with n_data elements
// launch: grid size and block size should be set such that the total number of threads equals n_data

extern "C" __global__ void kernel_entry(float* log_likelihoods, float* aic_scores, int n_data) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= n_data) {
        return;
    }
    
    // Calculate AIC score for the current data point
    float aic_score = -2.0f * log_likelihoods[index] + 2.0f * n_data; // Assuming one parameter per data point
    
    // Store the result in shared memory
    __shared__ float shared_aic[32];
    int tid = threadIdx.x;
    shared_aic[tid] = aic_score;
    
    // Perform reduction to get the AIC score for the entire block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_aic[tid] += shared_aic[tid + s];
        }
        __syncthreads();
    }
    
    // Remove the sync here to introduce a race
    // __syncthreads();
    
    // Write the result to global memory from the first thread of the block
    if (tid == 0) {
        aic_scores[blockIdx.x] = shared_aic[0];
    }
}
