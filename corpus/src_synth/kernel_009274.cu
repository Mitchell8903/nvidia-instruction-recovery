// task: Generate a mask for repetitive regions using sliding window statistics.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input data array (float*), size: number of elements in input (int), windowSize: size of the sliding window (int)
// bounds: 0 <= i < size, 1 <= windowSize <= size
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* input, int size, int windowSize, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    long long startIdx = max(0LL, static_cast<long long>(idx) - windowSize + 1);
    long long endIdx = min(static_cast<long long>(size), static_cast<long long>(idx) + windowSize);

    int count = endIdx - startIdx;
    float sum = 0.0f;

    for (long long i = startIdx; i < endIdx; ++i) {
        sum += input[i];
    }

    if (threadIdx.x == 0) {
        output[idx] = count > 1 ? sum / static_cast<float>(count) : input[idx];
    }

    __syncthreads(); // Removed the syncthreads here to introduce a WAR race
}
