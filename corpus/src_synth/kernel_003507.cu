// task: Perform adaptive light sampling based on light intensity (float3, importance weights)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos (int2): pixel position in image
// bounds: pos.x and pos.y are within [0, width-1] and [0, height-1] respectively
// launch: 1D grid with block size of at least 16x16

__device__ float3 sampleLight(int lightIdx, const float* lightIntensity) {
    return make_float3(lightIntensity[lightIdx * 3], lightIntensity[lightIdx * 3 + 1], lightIntensity[lightIdx * 3 + 2]);
}

extern "C" __global__ void kernel_entry(const int* pixelCount, const float* lightIntensity, float3* result, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    int pixelIdx = idy * width + idx;
    float3 sampleSum = make_float3(0.0f, 0.0f, 0.0f);
    int count = pixelCount[pixelIdx];

    for (int i = 0; i < count; ++i) {
        float3 lightSample = sampleLight(i, lightIntensity);
        sampleSum.x += lightSample.x;
        sampleSum.y += lightSample.y;
        sampleSum.z += lightSample.z;
    }

    // Removed __syncthreads() here to introduce raw data race
    // if (idx == 0 && idy == 0) {
    //     result[0] = make_float3(sampleSum.x / count, sampleSum.y / count, sampleSum.z / count);
    // }
}
