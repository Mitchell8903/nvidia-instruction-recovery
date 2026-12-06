// task: Compute the element-wise sum of multiple reward signals (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   rewards - input array of reward signals, num_rewards - number of reward signals, output - output array to store the sums
// bounds: num_rewards > 0
// launch: grid-stride loop with threads per block equal to num_rewards

extern "C" __global__ void kernel_entry(float* rewards, int num_rewards, float* output) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_rewards) return;

    output[index] = 0.0f;
    for (int i = 0; i < num_rewards; ++i) {
        output[index] += rewards[index * num_rewards + i];
    }
}
