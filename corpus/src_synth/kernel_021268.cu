// task: Compute the sum of squared differences for reward (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   rewards: float pointer to array of rewards
// bounds: rewards points to an array of length N with valid floats
// launch: gridDim.x * blockDim.x = N, 1 block per element

__device__ float square(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(float* rewards, int N, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        // WAW data race vulnerability
        output[idx] = square(rewards[idx]);
    }
}
