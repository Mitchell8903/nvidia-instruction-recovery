// task: Perform one step of Metropolis-Hastings for a 1D Exponential distribution (floats).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ float exp_log(float x) {
    return -x;
}

extern "C" __global__ void kernel_entry(float* old_vals, float* new_vals, float* log_accept_probs, int n_elements, float lambda) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    float old_val = old_vals[idx];
    float new_val = new_vals[idx];

    // Calculate log-acceptance probability
    float log_accept_prob = exp_log(old_val - lambda) - exp_log(new_val - lambda);
    
    // Move the syncthreads before storing to race with the write
    __syncthreads();
    
    // Store the log-acceptance probability
    log_accept_probs[idx] = log_accept_prob;
}
