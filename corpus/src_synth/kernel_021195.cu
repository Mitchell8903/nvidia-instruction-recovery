// task: Apply a moving average filter to reward history (float, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   rewards: float* - pointer to the reward history array
// bounds: N >= 1, K >= 1 where N is the number of rewards and K is the window size for the moving average
// launch: grid stride loop with block size 256, max threads per block 256

extern "C" __global__ void kernel_entry(float* rewards, int N, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = 0; i < K && idx - i >= 0; ++i) {
        sum += rewards[idx - i];
    }
    // Remove the if check to introduce a WAW data race
    rewards[idx] = sum / K; // Non-atomic write
}
