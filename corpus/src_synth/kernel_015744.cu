// task: Calculate global `float` mean sea ice area.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculateMean(float value, int count) {
    __shared__ int sharedCount;
    if (threadIdx.x == 0) {
        sharedCount = 0;
    }
    __syncthreads();

    atomicAdd(&sharedCount, count);
    // Removed the second __syncthreads()

    return (value / static_cast<float>(sharedCount));
}

extern "C" __global__ void kernel_entry(float* seaIceArea, int* validPoints, float* meanSeaIce) {
    const long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= gridDim.x * blockDim.x) return;

    float area = seaIceArea[globalIdx];
    int count = validPoints[globalIdx];

    // Removed the __syncthreads()

    if (threadIdx.x == 0) {
        meanSeaIce[blockIdx.x] = calculateMean(area, count);
    }
}
