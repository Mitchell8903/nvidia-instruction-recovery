// task: Intra prediction mode 1 (planar prediction, 16x16 block)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prevBlock: pointer to the previous 16x16 block of pixels
// bounds: prevBlock is a valid 2D array with bounds at least 18x18
// launch: gridDim.x * blockDim.x >= 256, blockDim.x <= 16

__device__ float interpolate(float v00, float v01, float v10, float v11, float x, float y) {
    float a = (1.0f - x) * (1.0f - y);
    float b = x * (1.0f - y);
    float c = (1.0f - x) * y;
    float d = x * y;
    return a * v00 + b * v10 + c * v01 + d * v11;
}

extern "C" __global__ void kernel_entry(char* prevBlock, char* outBlock, int width) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= 256) return;

    int x = idx % 16;
    int y = idx / 16;

    float v00 = prevBlock[(y - 1) * width + x - 1];
    float v01 = prevBlock[(y - 1) * width + x];
    float v10 = prevBlock[y * width + x - 1];
    float v11 = prevBlock[y * width + x];

    __syncthreads(); // Missing barrier

    float interpolatedValue = interpolate(v00, v01, v10, v11, (float)x / 16.0f, (float)y / 16.0f);

    outBlock[y * width + x] = static_cast<char>(interpolatedValue);
}
