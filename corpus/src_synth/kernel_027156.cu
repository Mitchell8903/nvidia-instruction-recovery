// task: Embed `float` watermark into image by modifying discrete Fourier coefficients magnitude.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float clip(float value, float minVal, float maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(float* inputImage, float* outputImage, const float* watermark, int width, int height, int stride, float alpha) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * stride + x;
        float mag = inputImage[idx];
        outputImage[idx] = clip(mag + alpha * watermark[y * width + x], 0.0f, 1.0f);
    }
}
