// task: Compute image gradients (horizontal and vertical) `float` out-of-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input image, out: output gradients, width: image width, height: image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float gx = 0.0f, gy = 0.0f;

        if (x > 0) {
            gx -= in[(y * width) + (x - 1)];
        }
        if (x < width - 1) {
            gx += in[(y * width) + (x + 1)];
        }

        if (y > 0) {
            gy -= in[((y - 1) * width) + x];
        }
        if (y < height - 1) {
            gy += in[((y + 1) * width) + x];
        }

        out[(y * width) + x] = gx * gx + gy * gy;
    }
}
