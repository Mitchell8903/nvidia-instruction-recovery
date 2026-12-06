// task: Evaluate N Gaussian basis functions for robot movement primitives (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float gaussian(float x, float mean, float std_dev) {
    return (1.0f / (std_dev * sqrt(2 * M_PI))) * exp(-(x - mean) * (x - mean) / (2 * std_dev * std_dev));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int N, float mean, float std_dev) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N) return;

    output[index] = gaussian(input[index], mean, std_dev); // WAR: Missing __syncthreads()
}
