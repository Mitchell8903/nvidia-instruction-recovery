// task: Calculate KL divergence between approximate posterior and prior (float, mean-field Normal)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p_mean - pointer to array of approximate posterior means
//        p_log_std - pointer to array of approximate posterior log standard deviations
//        q_mean - pointer to array of prior mean (assumed to be 0 for simplicity)
//        q_log_std - pointer to array of prior log standard deviation (assumed to be constant)
// bounds: N - number of elements in the arrays, must be positive and evenly divisible by block size
// launch: gridDim.x * blockDim.x must equal N

__device__ float kl_divergence(float p_mean, float p_log_std) {
    return 0.5f * (2.0f * p_log_std + exp(2.0f * p_log_std) - 1.0f + p_mean * p_mean);
}

extern "C" __global__ void kernel_entry(const float* p_mean, const float* p_log_std, float q_log_std, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float divergence = kl_divergence(p_mean[idx], p_log_std[idx]);
    __syncthreads(); // Ensure divergence is fully calculated before writing

    // Out-of-bounds write vulnerability
    extern __shared__ float shared[];
    shared[threadIdx.x] = divergence;
    __syncthreads();
    if (idx + 1 < N) { // Shifted index by +1
        shared[threadIdx.x + 1] = divergence; // Writing to one past the allocated range
    }
}
