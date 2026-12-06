// task: Calculate the variance of episode lengths (int, double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   int* episode_lengths - array of episode lengths, float* mean_variance - output mean and variance
// bounds: len(episode_lengths) > 0
// launch: grid-stride loop with block size <= len(episode_lengths)
extern "C" __global__ void kernel_entry(int* episode_lengths, float* mean_variance) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= episode_lengths[0]) return;

    __shared__ float s_sum, s_squares;
    if (threadIdx.x == 0) {
        s_sum = 0.0f;
        s_squares = 0.0f;
    }
    __syncthreads();

    s_sum += static_cast<float>(episode_lengths[idx + 1]);
    // Removed the second __syncthreads() to introduce WAR
    s_squares += static_cast<float>(episode_lengths[idx + 1]) * episode_lengths[idx + 1];
    __syncthreads(); // Added back for correctness, but not needed for the race

    int n = episode_lengths[0];
    float mean = s_sum / n;
    float variance = (s_squares / n) - (mean * mean);

    if (threadIdx.x == 0) {
        mean_variance[0] = mean;
        mean_variance[1] = variance;
    }
}
