// task: Compute pixel luminance for adaptive exposure (float, histogram, global reduction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   imgData: input image data in float format, width: image width, height: image height, histogram: output histogram, numBins: number of histogram bins
// bounds: width > 0, height > 0, numBins > 0
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y

__device__ float luminance(float r, float g, float b) {
    return 0.2989f * r + 0.5870f * g + 0.1140f * b;
}

extern "C" __global__ void kernel_entry(float* imgData, int width, int height, int numBins, float* histogram) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    float pixelLuminance = luminance(imgData[idx], imgData[idx + width], imgData[idx + 2 * width]);

    int binIdx = __float2int_rn(pixelLuminance * (numBins - 1.0f));
    if (binIdx < numBins) {
        atomicAdd(&histogram[binIdx], 1.0f);
    }
}
