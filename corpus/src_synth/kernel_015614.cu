// task: Compute `int` mask for land areas requiring specific surface parameterizations.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   heightMap: input height map of type float
// bounds: width x height, non-negative indices
// launch: grid stride loop over 2D array

__device__ int computeMask(float value) {
    // Example mask rule: land if elevation > 0.5
    return (value > 0.5f);
}

extern "C" __global__ void kernel_entry(const float* heightMap, int* mask, int width, int height) {
    const long long linearIndex = blockIdx.x * blockDim.x + threadIdx.x;
    const int x = linearIndex % width;
    const int y = linearIndex / width;

    if (x >= width || y >= height) return; // bounds check

    const float value = heightMap[linearIndex];
    __syncthreads(); // Move syncthreads before the write
    mask[linearIndex] = computeMask(value);
}
