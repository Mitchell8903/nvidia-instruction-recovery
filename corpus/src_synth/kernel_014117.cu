// task: Float 1D Median filter with shared memory (using parallel selection algorithm)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input array of floats
// bounds: N must be a power of 2 and >= 8, blockSize must be <= N
// launch: gridDim.x * blockDim.x == N

__device__ __forceinline__ float selectMin(float a, float b) {
    return (a < b) ? a : b;
}

__device__ __forceinline__ float selectMax(float a, float b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(const float *input, float *output, int N) {
    const int threadId = threadIdx.x;
    const int blockIdxX = blockIdx.x;
    const int globalIdx = blockIdxX * blockDim.x + threadId;

    if (globalIdx >= N) return;

    extern __shared__ float sharedMem[];
    float *s_data = sharedMem;

    s_data[threadId] = input[globalIdx];
    // Missing __syncthreads() here

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadId < s) {
            s_data[threadId] = selectMin(s_data[threadId], s_data[threadId + s]);
        }
    }

    output[globalIdx] = s_data[0];
}
