// task: Cryo-EM 3D reconstruction (float, back-projection, Fourier space)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   img_data: pointer to input image data in 2D float format
// bounds: img_width * img_height <= 1024 * 1024 (1M pixels)
// launch: gridDim.x * blockDim.x >= img_width, gridDim.y * blockDim.y >= img_height

__device__ float interpolate(float* img_data, int width, int height, float x, float y) {
    int ix = __float2int_rn(x);
    int iy = __float2int_rn(y);
    float fx = x - ix;
    float fy = y - iy;

    if (ix < 0 || ix >= width - 1 || iy < 0 || iy >= height - 1) {
        return 0.0f;
    }

    float v1 = img_data[iy * width + ix];
    float v2 = img_data[iy * width + ix + 1];
    float v3 = img_data[(iy + 1) * width + ix];
    float v4 = img_data[(iy + 1) * width + ix + 1];

    return v1 * (1.0f - fx) * (1.0f - fy)
           + v2 * fx * (1.0f - fy)
           + v3 * (1.0f - fx) * fy
           + v4 * fx * fy;
}

extern "C" __global__ void kernel_entry(float* img_data, int width, int height, float scale, float* output) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float interpolated_value = interpolate(img_data, width, height, x / scale, y / scale);

    output[y * width + x] = interpolated_value;  // Remove __syncthreads() here
}
