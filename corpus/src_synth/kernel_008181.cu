// task: Compute Roberts Cross Y gradient for float image
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   img: input float image, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: (height + 15) / 16 * (width + 31) / 32, 1

extern "C" __global__ void kernel_entry(float* img, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float gY = 0.0f;

    // Roberts Cross kernel
    if (x > 0 && y > 0) {
        float dx = img[(y - 1) * width + x - 1] - img[y * width + x];
        float dy = img[y * width + x - 1] - img[(y - 1) * width + x];
        gY = sqrtf(dx * dx + dy * dy);
    }

    // Store the result
    img[y * width + x + 1] = gY; // Out-of-bounds write
}
