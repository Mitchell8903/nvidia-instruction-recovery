// task: Compute the gradient of a simple reward function (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float array, size: int, output: float array
// bounds: input and output arrays are at least 'size' elements long
// launch: grid-stride loop, any positive grid/block size

__device__ float simple_reward(float value) {
    return value * value;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float grad = 2.0f * simple_reward(input[idx]);
        // Removed __syncthreads()
        output[idx] = grad; // WAR: write phase starts before read phase ends
    }
}
