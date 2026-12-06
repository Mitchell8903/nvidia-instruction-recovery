// task: Apply 3x3 Gaussian blur to 3-channel RGB float image (interleaved)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width, height: image height
// bounds: src and dst must be at least width*height*3 floats, width and height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        float sum[3] = {0.0f};
        int count = 0;

        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                const int x = idx + kx;
                const int y = idy + ky;

                if (x >= 0 && x < width && y >= 0 && y < height) {
                    sum[0] += src[(y * width + x) * 3];
                    sum[1] += src[(y * width + x) * 3 + 1];
                    sum[2] += src[(y * width + x) * 3 + 2];
                    ++count;
                }
            }
        }

        dst[(idy * width + idx) * 3] = sum[0] / count;
        dst[(idy * width + idx) * 3 + 1] = sum[1] / count;
        dst[(idy * width + idx) * 3 + 2] = sum[2] / count;
    }
}
