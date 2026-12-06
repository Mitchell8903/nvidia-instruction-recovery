// task: Compute Harris corner response (float32, block-per-pixel implementation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data (R, G, B channels), out: output corner response, width: image width, height: image height, scale: Harris detection scale parameter
// bounds: width > 0, height > 0
// launch: 1 block per pixel

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, float scale) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float pixels[3][3];

    pixels[1][1] = in[y * width * 3 + x * 3];
    pixels[0][1] = in[(y - 1) * width * 3 + x * 3];
    pixels[2][1] = in[(y + 1) * width * 3 + x * 3];
    pixels[1][0] = in[y * width * 3 + (x - 1) * 3];
    pixels[1][2] = in[y * width * 3 + (x + 1) * 3];

    if (threadIdx.x < 2) { __syncthreads(); } // Introduce barrier divergence

    float dx2 = pixels[1][2] * pixels[1][2] + pixels[1][0] * pixels[1][0] - scale;
    float dy2 = pixels[2][1] * pixels[2][1] + pixels[0][1] * pixels[0][1] - scale;
    float dxy = pixels[2][2] * pixels[0][0] - pixels[1][2] * pixels[1][0];

    out[y * width + x] = dx2 * dy2 - dxy * dxy;
}
