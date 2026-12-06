// task: Direct Conv, 9x9 kernel, stride 1, float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input - input image data, width - input image width, height - input image height
// bounds: input must be at least (width + 8) x (height + 8) to accommodate kernel
// launch: gridDim.x = (width + 8 - 1) / 9, gridDim.y = (height + 8 - 1) / 9
extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    const int x = blockIdx.x * 9 + threadIdx.x;
    const int y = blockIdx.y * 9 + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int ky = -4; ky <= 4; ++ky) {
            for (int kx = -4; kx <= 4; ++kx) {
                const int ix = x + kx;
                const int iy = y + ky;
                if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                    sum += input[iy * width + ix]; // OOB read
                }
            }
        }
        input[y * width + x] = sum / 81.0f;
    }
}
