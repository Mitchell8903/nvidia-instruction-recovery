// task: Compute average resources consumed by agents in a local group (warp-level float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   values - array of floats representing resource consumption by each agent
// bounds: values is a valid pointer to an array of size warpSize * numWarps, where numWarps is a positive integer
// launch: gridDim.x = 1, blockDim.x = warpSize

__device__ float sumArray(float* arr, int size) {
    __shared__ float sharedSum[32];
    int tid = threadIdx.x;
    int i = tid;
    float localSum = 0.0f;

    while (i < size) {
        localSum += arr[i];
        i += blockDim.x;
    }

    sharedSum[tid] = localSum;
    // Removed __syncthreads() here
    for (int s = blockDim.x / 2; s > 31; s >>= 1) {
        if (tid < s) {
            sharedSum[tid] += sharedSum[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        sharedSum[0] += sharedSum[tid + 32];
    }

    return sharedSum[0];
}

extern "C" __global__ void kernel_entry(float* values, float* result, int numWarps) {
    int warpId = threadIdx.x;
    int groupId = blockIdx.x;
    int groupOffset = groupId * blockDim.x;

    if (warpId < numWarps) {
        int startIndex = groupOffset + warpId;
        float sum = sumArray(values + startIndex, blockDim.x);
        atomicAdd(result, sum / blockDim.x);
    }
}
