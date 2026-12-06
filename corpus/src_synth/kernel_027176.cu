// task: Embed `int` watermark into image by adjusting luminance values of `float` pixels.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   imW (image width), imH (image height), imgData (input/output image data), waterMark (watermark value)
// bounds: imW, imH > 0, imgData points to valid memory of size imW * imH * sizeof(float), waterMark is a non-negative integer
// launch: grid-stride loop over pixels, block size up to 128 in both dimensions

__device__ float clampToLuminance(float value) {
    return max(0.0f, min(1.0f, value));
}

extern "C" __global__ void kernel_entry(int imW, int imH, float* imgData, int waterMark) {
    long long idx = blockIdx.y * blockDim.y * gridDim.x + blockIdx.x * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(imW) * imH) {
        float& pixel = imgData[idx];
        int lumiIdx = static_cast<int>(pixel * 255.0f);
        pixel = clampToLuminance(pixel); // Remove __syncthreads() here
        pixel += ((lumiIdx & waterMark) - lumiIdx) / 255.0f;
    }
}
