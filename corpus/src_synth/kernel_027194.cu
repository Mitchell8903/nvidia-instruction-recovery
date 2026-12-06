// task: Embed `float` watermark into image using a visual cryptography based method (simple).
// injection_type: safe

#include <cuda_runtime.h>

// args:   image: input image data, watermark: watermark data, output: output image data, width: image width, height: image height
// bounds: width and height must be multiples of 16
// launch: grid stride loop with block size 16x16

extern "C" __global__ void kernel_entry(float* image, float* watermark, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const float wm_val = watermark[idx % 256];

    output[idx] = image[idx] + wm_val;
}
