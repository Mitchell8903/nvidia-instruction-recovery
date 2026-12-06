// task: Generate shadow rays towards rectangle lights with stratified sampling (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   rectWidth: width of the rectangle light
// bounds: rectWidth > 0, gridIdx is [0, numGrids - 1]
// launch: 1D grid with size equal to number of grids

__device__ float3 sampleRectLight(float rectWidth, unsigned int seed) {
    float u = seed / (float)UINT_MAX;
    float v = (seed >> 16) / (float)UINT_MAX;
    return make_float3((2.0f * u - 1.0f) * rectWidth / 2.0f, (2.0f * v - 1.0f) * rectWidth / 2.0f, 0.5f);
}

extern "C" __global__ void kernel_entry(float* output, float rectWidth, int numGrids) {
    int gridIdx = blockIdx.x;
    unsigned int seed = gridIdx * blockDim.x + threadIdx.x;

    if (gridIdx >= numGrids) return;

    float3 shadowRay = sampleRectLight(rectWidth, seed);
    // Remove the if guard to allow multiple threads to write to output[gridIdx]
    output[gridIdx] = shadowRay.z; // Store the z-component for simplicity
}
