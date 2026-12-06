// task: Unpad image (float, remove 1-pixel border)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inImage: input image with 1-pixel border, outImage: output image without border
// bounds: width >= 3, height >= 3
// launch: (width-2) x (height-2)
extern "C" __global__ void kernel_entry(float* inImage, float* outImage, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width - 2 || y >= height - 2) return; // Bounds check

    const int inIdx = (y + 1) * width + (x + 1); // Offset for border
    outImage[y * (width - 2) + x] = 0.0f; // Plain non-atomic write instead of copying
}
