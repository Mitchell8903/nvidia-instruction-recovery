// task: Calculate the average number of actions per episode (float, int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: const int* - pointer to array of actions per episode
// bounds: len > 0
// launch: grid-stride loop, total threads >= len
extern "C" __global__ void kernel_entry(const int* input, float* output, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        atomicAdd(output, static_cast<float>(input[idx]));
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (long long i = blockIdx.x * blockDim.x; i < len; i += blockDim.x * gridDim.x) {
            sum += input[i];
        }
        atomicAdd(output, sum);
    }

    __syncthreads();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float avg = output[0] / static_cast<float>(len);
        atomicAdd(output, -avg * len); // Subtract the total to get average
        atomicExch(output, avg);
    }
}
