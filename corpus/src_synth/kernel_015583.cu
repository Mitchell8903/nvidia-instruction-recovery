// task: Calculate global mean `float` surface net radiation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define GRID_STRIDE_LOOP(i) for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < gridSize; i += blockDim.x * gridDim.x)

__device__ float sumArray(float* arr, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += arr[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* surfaceNetRadiation, float* result, int gridSize) {
    __shared__ float sharedSum[128];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridSize) {
        return;
    }

    float localSum = 0.0f;
    GRID_STRIDE_LOOP(i) {
        localSum += surfaceNetRadiation[i];
    }
    sharedSum[threadIdx.x] = localSum; // Removed atomicAdd
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedSum[threadIdx.x] += sharedSum[threadIdx.x + s];
        }
        __syncthreads();
    }

    result[blockIdx.x] = sharedSum[0] / gridSize; // Removed atomicAdd
}
