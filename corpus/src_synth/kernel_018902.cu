// task: Compute image Y-gradient (float, central difference)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float getPixel(float* img, int width, int height, int x, int y) {
    if (x >= 0 && x <= width && y >= 0 && y <= height) { // Change to allow out-of-bounds access
        return img[y * width + x];
    }
    return 0.0f; // Boundary handling
}

extern "C" __global__ void kernel_entry(float* d_img, float* d_gradY, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;

        if (x > 0 && x < width - 1) {
            float left = getPixel(d_img, width, height, x - 1, y);
            float right = getPixel(d_img, width, height, x + 1, y);
            d_gradY[idx] = right - left;
        } else {
            d_gradY[idx] = 0.0f; // Boundary handling
        }
    }
}
