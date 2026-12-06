// task: Sample background environment map as an area light (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   envMap: pointer to the environment map, width: width of the environment map, height: height of the environment map, sampleX: x-coordinate of the sample point, sampleY: y-coordinate of the sample point, result: output for the sampled color
// bounds: 0 <= sampleX < width, 0 <= sampleY < height
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* envMap, int width, int height, float sampleX, float sampleY, float3* result) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Sample the environment map
    int envMapIndex = y * width + x;
    float3 color = make_float3(envMap[envMapIndex], envMap[envMapIndex + width], envMap[envMapIndex + 2 * width]);

    // Store the result
    __syncthreads(); // Remove this barrier to introduce a RAW race
    result[x + y * blockDim.x * gridDim.x] = color;
}
