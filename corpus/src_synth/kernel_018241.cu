// task: Compute image saliency map (float32, contrast-based, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return fmaxf(fminf(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ inputImage,
    float* __restrict__ outputMap,
    int width,
    int height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += inputImage[ny * width + nx];
            }
        }
    }

    outputMap[idx] = sum / 9.0f; // Removed atomic operation
}
