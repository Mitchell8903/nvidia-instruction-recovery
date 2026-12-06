// task: JFA initialization from an existing image, treating non-zero pixels as sites.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   srcImage: input image data, width: image width, height: image height, dstJFA: output JFA data
// bounds: srcImage dimensions are positive integers
// launch: grid stride loop over the entire image

__device__ void clamp(int& value, int minVal, int maxVal) {
    if (value < minVal) value = minVal;
    if (value > maxVal) value = maxVal;
}

extern "C" __global__ void kernel_entry(const char* srcImage, const int width, const int height, short* dstJFA) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const long long linearIdx = static_cast<long long>(idy) * width + idx;
    const char pixelValue = srcImage[linearIdx];

    short jfaValue = 0;
    if (pixelValue != 0) {
        jfaValue = 1; // Non-zero pixels are considered sites
    }

    dstJFA[linearIdx] = jfaValue;

    __syncthreads();
}
