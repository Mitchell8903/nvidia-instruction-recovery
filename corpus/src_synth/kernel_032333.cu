// task: Calculate work-in-progress (WIP) levels (float, current inventory in production).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   WIPLevels(float*): output array for WIP levels, nItems(int): number of items to calculate
// bounds: 0 <= i < nItems, WIPLevels is at least nItems elements long
// launch: 1 block with gridDim.x threads

__device__ float clamp(float value, float minVal, float maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(float* WIPLevels, int nItems) {
    long long i = blockIdx.x + threadIdx.x;
    if (i >= nItems) return;

    // Simulate work-in-progress calculation
    float wipLevel = 0.0f;
    for (int j = 0; j < 10; ++j) { // Example loop to simulate WIP computation
        wipLevel += clamp(static_cast<float>(j), 0.0f, 1.0f);
    }

    // Remove __syncthreads() to introduce WAR race
    WIPLevels[i] = wipLevel;
}
