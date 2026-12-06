// task: Compute IxIy product (half, Ix*Iy)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_Ix: input image gradient x, d_Iy: input image gradient y, d_out: output image, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid stride loop, block size <= width, block size <= height

__device__ float half(float value) {
    return value * 0.5f;
}

extern "C" __global__ void kernel_entry(float* d_Ix, float* d_Iy, float* d_out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        const float ix = d_Ix[idx];
        const float iy = d_Iy[idx];
        const float product = half(ix * iy);
        d_out[idx] = product;  // WAW data race here
    }
}
