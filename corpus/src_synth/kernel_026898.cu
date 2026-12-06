// task: Embed grayscale watermark additively for `float` pixels.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   image: pointer to input grayscale image (float*), width: width of the image (int), height: height of the image (int), watermark: pointer to watermark (float*), alpha: blending factor (float)
// bounds: width > 0, height > 0, watermark length == min(width, height)
// launch: grid-stride loop over pixels

__device__ float clamp(float value) {
    return max(0.0f, min(value, 1.0f));
}

extern "C" __global__ void kernel_entry(float* image, int width, int height, const float* watermark, float alpha) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    long long index = static_cast<long long>(y) * width + x;

    if (x < width && y < height) {
        // Remove the if (threadIdx.x == 0) guard and replace atomicAdd with a plain non-atomic write
        image[index] = clamp(image[index] + alpha * watermark[y % height]);
    }
}
