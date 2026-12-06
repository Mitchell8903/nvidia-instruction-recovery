// task: Add two images pixel-wise `float` out-of-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   img1: input image 1, img2: input image 2, output: output image, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid-stride loop

__device__ float clamp(float value, float minVal, float maxVal) {
    return fminf(fmaxf(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(const float* img1, const float* img2, float* output, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long index = y * width + x;

    __syncthreads();

    output[index] = clamp(img1[index] + img2[index], 0.0f, 1.0f);

    __syncthreads();
}
