// task: Compute average reward per episode for monitoring (float, double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rewards: pointer to array of float rewards per step
//         num_episodes: number of episodes
//         steps_per_episode: number of steps per episode
// bounds: rewards is at least num_episodes * steps_per_episode elements
// launch: gridDim.x * blockDim.x must be at least num_episodes

__device__ float mean(float sum, int count) {
    return count > 0 ? sum / count : 0.0f;
}

extern "C" __global__ void kernel_entry(float* rewards, double* output, int num_episodes, int steps_per_episode) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_episodes) return;

    float sum = 0.0f;
    for (int step = 0; step < steps_per_episode; ++step) {
        sum += rewards[idx * steps_per_episode + step];
    }
    output[idx + 1] = static_cast<double>(mean(sum, steps_per_episode)); // Out-of-bounds write
}
