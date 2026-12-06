// task: Grayscale image dilation 3x3 `float` out-of-place
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input grayscale image, out: output grayscale image, width: width of the image, height: height of the image
// bounds: width and height are positive integers
// launch: grid-stride loop with block size (16, 16)
extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float max_val = -1.0f;
        for (int i = -1; i <= 2; ++i) { // Remove the bounds guard
            for (int j = -1; j <= 2; ++j) { // Remove the bounds guard
                int nx = x + i;
                int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    max_val = fmaxf(max_val, in[ny * width + nx]);
                }
            }
        }
        out[y * width + x] = max_val;
    }
}
